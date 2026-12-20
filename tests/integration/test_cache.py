"""Candidate cache regressions for both commands. Runs without Yahoo data."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("PERDIF_BIN_DIR", ROOT)).resolve()


class CandidateCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "input"
        self.cache = self.root / "local files" / "cache"
        self.cv = self.data / "CV.csr"
        self.entry = self.cache / "CV.csr.pdc"
        for folder in ("selected_item_models", "CV_item_models"):
            models = self.data / folder
            models.mkdir(parents=True)
            (models / "ring.model").write_text("2 1\n3 0.75 4 0.25\n4 1\n5 1\n6 1\n1 1")
        (self.data / "R.csr").write_text("1 1\n4 1\n")
        (self.data / "R_full.csr").write_text("1 1 2 1\n4 1 5 1\n")
        # Repeat a negative after a different one, and omit the final newline.
        self.cv.write_text("1 2 2 5\n1 4 2 1\n1 5 2 2\n1 4 2 1")
        (self.data / "TestSet.csr").write_text("1 3 2 6\n1 4 2 1\n1 5 2 2\n1 4 2 1")

    def command(self, name, program="learn", cached=True, success=True, extra=()):
        args = [BIN / ("perdif_" + program), f"-input_dir={self.data}",
                f"-output_dir={self.root / name}", "-usr_threads=2", "-max_walk=6",
                "-save_vals", *extra]
        if cached:
            args.append(f"-cache_dir={self.cache}")
        run = subprocess.run(args, cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0 if success else 1, run.stderr)
        return run.stderr

    def results(self, name):
        root = self.root / name
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*")
                if p.is_file() and p.suffix != ".tsv"}

    def test_text_cold_and_warm(self):
        self.command("text", cached=False)
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.command("cold").count("Candidate cache wrote:"), 2)
        self.assertEqual(self.command("warm").count("Candidate cache hit:"), 2)
        for name in ("cold", "warm"):
            self.assertEqual(self.results(name), self.results("text"))
        meta = (self.root / "warm/learn.tsv").read_text()
        self.assertIn(f"cache_dir\t{self.cache}\n", meta)
        self.assertIn("kernels\tbatch\n", meta)
        self.command("validation", "mselect", cached=False)
        log = self.command("reused", "mselect", extra=("-reference",))
        self.assertEqual(log.count("Candidate cache hit:"), 1)
        self.assertEqual(self.results("reused"), self.results("validation"))
        meta = (self.root / "reused/mselect.tsv").read_text()
        self.assertIn("kernels\treference\n", meta)

    def test_source_is_authoritative(self):
        self.command("before")
        stat = self.cv.stat()
        self.cv.write_text(self.cv.read_text().replace("1 2", "1 3", 1))
        os.utime(self.cv, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        log = self.command("after")
        self.assertIn(f"Candidate cache wrote: {self.cv}", log)
        self.assertIn("Candidate cache hit:", log)
        self.command("expected", cached=False)
        self.assertNotEqual(self.results("after"), self.results("before"))
        self.assertEqual(self.results("after"), self.results("expected"))
        self.cv.write_text("1 2 2 5\n1 2 2 1")
        self.assertIn("invalid candidate", self.command("bad", success=False))
        self.cv.unlink()
        self.assertIn("CV.csr", self.command("missing", success=False))

    def test_corruption_is_repaired(self):
        self.command("initial")
        pristine = self.entry.read_bytes()
        for label, content in {
            "bad version": bytes(8) + pristine[8:],
            "overflow": pristine[:24] + b"\xff" * 8 + pristine[32:],
            "truncated": pristine[:-2],
            "trailing data": pristine + b"!",
            "payload": pristine[:40] + bytes(4) + pristine[44:],
            "checksum": pristine[:-1] + bytes([pristine[-1] ^ 1]),
        }.items():
            with self.subTest(label=label):
                self.entry.write_bytes(content)
                self.assertIn("Candidate cache wrote:", self.command("repaired"))
                self.assertEqual(self.entry.read_bytes(), pristine)
                self.assertEqual(self.results("initial"), self.results("repaired"))

    def test_warm_read_checks_new_histories(self):
        self.command("before")
        (self.data / "R.csr").write_text("4 1\n4 1\n")
        self.assertIn("invalid candidate", self.command("leak", success=False))

    def test_model_dimensions_change(self):
        self.command("initial")
        model = self.data / "selected_item_models/ring.model"
        model.write_text(model.read_text() + "\n\n")
        self.assertEqual(self.command("expanded").count("Candidate cache wrote:"), 2)
        self.assertEqual(self.command("repeat").count("Candidate cache hit:"), 2)

    def test_concurrent_commands(self):
        names = ["run" + str(i) for i in range(4)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.command, names))
        self.assertEqual(self.command("warm").count("Candidate cache hit:"), 2)
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()),
                         ["CV.csr.pdc", "TestSet.csr.pdc"])
        for name in names:
            self.assertEqual(self.results(name), self.results("warm"))

    def test_invalid_directory(self):
        self.command("empty", cached=False, success=False, extra=("-cache_dir=",))
        self.cache.parent.mkdir()
        self.cache.write_text("untouched")
        self.command("blocked", success=False)
        self.assertEqual(self.cache.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
