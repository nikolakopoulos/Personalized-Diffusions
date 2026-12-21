"""Input cache regressions for both commands. Runs without Yahoo data."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("PERDIF_BIN_DIR", ROOT)).resolve()


class CacheFixture(unittest.TestCase):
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


class CandidateCache(CacheFixture):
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
        for flags in ((), ("-input_threads=4",)):
            self.assertIn("invalid candidate", self.command("leak", success=False, extra=flags))

    def test_model_dimensions_change(self):
        self.command("initial")
        model = self.data / "selected_item_models/ring.model"
        model.write_text(model.read_text() + "\n\n")
        self.assertEqual(self.command("expanded").count("Candidate cache wrote:"), 2)
        self.assertEqual(self.command("repeat").count("Candidate cache hit:"), 2)

    def test_concurrent_commands(self):
        def launch(i):
            # Mix serial and parallel learners with selection sharing CV.csr.
            program = "mselect" if i % 2 else "learn"
            self.command(f"run{i}", program, extra=(f"-input_threads={i + 1}",))
            return program

        with ThreadPoolExecutor(max_workers=4) as pool:
            programs = list(pool.map(launch, range(4)))
        for program, count in (("learn", 2), ("mselect", 1)):
            log = self.command(program, program)
            self.assertEqual(log.count("Candidate cache hit:"), count)
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()),
                         ["CV.csr.pdc", "TestSet.csr.pdc"])
        for i, program in enumerate(programs):
            self.assertEqual(self.results(f"run{i}"), self.results(program))

    def test_invalid_directory(self):
        self.command("empty", cached=False, success=False, extra=("-cache_dir=",))
        self.cache.parent.mkdir()
        self.cache.write_text("untouched")
        self.command("blocked", success=False)
        self.assertEqual(self.cache.read_text(), "untouched")


class ParallelCandidates(CacheFixture):
    def setUp(self):
        super().setUp()
        self.held_out = self.data / "TestSet.csr"

    def test_invalid_input_budget(self):
        for value in ("0", "-1", "2x", "2147483647"):
            with self.subTest(value=value):
                self.command("bad", cached=False, success=False, extra=(f"-input_threads={value}",))

    def check_log(self, log, cv, test):
        lines = [line for line in log.splitlines() if line.startswith("Candidate cache ")]
        self.assertEqual(lines, [f"Candidate cache {cv}: {self.cv}",
                                 f"Candidate cache {test}: {self.held_out}"])

    def test_input_budgets_and_cache_interoperability(self):
        # Unequal candidate counts expose accidental sharing between splits.
        self.held_out.write_text(self.held_out.read_text() + "\n1 5 2 2")
        self.command("serial", cached=False)
        self.assertNotIn("input_threads", (self.root / "serial/learn.tsv").read_text())
        self.command("text", cached=False, extra=("-input_threads=4",))
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.results("text"), self.results("serial"))
        # Build with both split readers, then reuse those files with every budget.
        cold = self.command("cold", extra=("-input_threads=4", "-cache_inputs"))
        self.check_log(cold, "wrote", "wrote")
        self.assertEqual(self.results("cold"), self.results("serial"))
        for n in (1, 2, 3, 4, 64):
            with self.subTest(threads=n):
                name = f"budget-{n}"
                log = self.command(name, extra=(f"-input_threads={n}", "-cache_inputs"))
                self.check_log(log, "hit", "hit")
                meta = (self.root / name / "learn.tsv").read_text()
                self.assertIn(f"input_threads\t{n}\n", meta)
                self.assertIn("workers\t1\n", meta)
                self.assertEqual(self.results(name), self.results("serial"))
        self.command("select-text", "mselect", cached=False)
        log = self.command("select", "mselect", extra=("-input_threads=2",))
        self.assertIn(f"Candidate cache hit: {self.cv}", log)
        self.assertIn("input_threads\t2\n", (self.root / "select/mselect.tsv").read_text())
        self.assertEqual(self.results("select"), self.results("select-text"))

    def test_concurrent_input_errors_are_reported_in_split_order(self):
        self.command("prime")
        # Both sources are now invalid. A parallel read must join both
        # workers and report the same CV diagnostic as a serial read.
        self.cv.write_text("1 2 2 5\n1 -1 2 1")
        self.held_out.write_text("1 3 2 6\n1 4 2 6")
        for n in (1, 2, 4):
            with self.subTest(threads=n):
                log = self.command("invalid", success=False, extra=(f"-input_threads={n}",))
                self.assertEqual(log.strip(), f"{self.cv}:2: expected a positive one-based index")

    def test_independent_cache_recovery(self):
        self.command("initial")
        flags = ("-input_threads=4",)
        original = self.entry.read_bytes()
        # Both an early ID failure and a bad trailer must join the source check.
        for label, corrupt in (
            ("out-of-range", original[:40] + b"\xff" * 4 + original[44:]),
            ("checksum", original[:-1] + bytes([original[-1] ^ 1])),
        ):
            with self.subTest(damage=label):
                self.entry.write_bytes(corrupt)
                log = self.command(label, extra=flags)
                self.check_log(log, "wrote", "hit")
                self.assertEqual(self.entry.read_bytes(), original)
                self.assertEqual(self.results(label), self.results("initial"))

        # Now the binary payload is intact but its source has changed.
        stat = self.held_out.stat()
        self.held_out.write_text(self.held_out.read_text().replace("1 3", "1 6", 1))
        os.utime(self.held_out, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        log = self.command("refresh", extra=flags)
        self.check_log(log, "hit", "wrote")
        self.command("expected", cached=False)
        self.assertNotEqual(self.results("refresh"), self.results("initial"))
        self.assertEqual(self.results("refresh"), self.results("expected"))

    def test_invalid_split_cannot_use_or_replace_warm_entries(self):
        flags = ("-input_threads=4", "-cache_inputs")

        def entries():
            # Only models live in subdirectories and can be published independently.
            return {p.name: p.read_bytes() for p in self.cache.iterdir() if p.is_file()}

        original = self.held_out.read_bytes()
        self.held_out.write_bytes(original + b"\n1 3 2 1")
        self.assertIn("invalid candidate", self.command("cold", extra=flags, success=False))
        self.assertEqual(entries(), {})
        self.held_out.write_bytes(original)
        self.command("initial", extra=flags)
        saved = entries()
        self.assertEqual(len(saved), 4)
        # Force a rebuild of every split file. Even the valid split must wait.
        for name in ("R.csr", "R_full.csr", "CV.csr", "TestSet.csr"):
            path = self.data / name
            path.write_bytes(b" " + path.read_bytes())
        for path, content, error in (
            (self.cv, "1 2 2 5\n1 4\n", "expected one candidate"),
            (self.held_out, "1 3 2 6\n1 4 2 6", "invalid candidate"),
            (self.data / "R_full.csr", "1 1\n", "user count differs"),
            (self.data / "R_full.csr", "1 1 3 1\n4 1 5 1\n", "invalid candidate"),
        ):
            with self.subTest(path=path, error=error):
                original = path.read_bytes()
                path.write_text(content)
                self.assertIn(error, self.command("bad", extra=flags, success=False))
                self.assertEqual(entries(), saved)
                path.write_bytes(original)
        self.held_out.unlink()
        self.assertIn(str(self.held_out), self.command("missing", extra=flags, success=False))
        self.assertEqual(entries(), saved)
        # Selection reads CV only, even with more workers than input tasks.
        log = self.command("selection", "mselect", extra=flags)
        self.assertIn(f"Candidate cache wrote: {self.cv}", log)


class MatrixCache(CacheFixture):
    def setUp(self):
        super().setUp()
        self.model = self.data / "selected_item_models/ring.model"
        self.graph = self.cache / "selected/ring.model.pdc"
        self.history = self.cache / "R.csr.pdc"

    def cached(self, name, program="learn", success=True):
        return self.command(name, program, success=success, extra=("-cache_inputs",))

    def test_cold_and_warm_both_commands(self):
        self.command("missing-dir", cached=False, success=False, extra=("-cache_inputs",))
        self.command("text", cached=False)
        self.command("select-text", "mselect", cached=False)
        cold = self.cached("cold")
        self.assertEqual(cold.count("Model cache wrote:"), 1)
        self.assertEqual(cold.count("History cache wrote:"), 2)
        # Same model filename in the two directories. Only R and CV are shared.
        selection = self.cached("select", "mselect")
        self.assertEqual(selection.count("Model cache wrote:"), 1)
        self.assertEqual(selection.count("History cache hit:"), 1)
        self.assertIn("Model cache hit:", self.cached("select-warm", "mselect"))
        warm = self.cached("warm")
        self.assertEqual(warm.count("Model cache hit:"), 1)
        self.assertEqual(warm.count("History cache hit:"), 2)
        for metadata in ("warm/learn.tsv", "select-warm/mselect.tsv"):
            self.assertIn("cache_inputs\t1\n", (self.root / metadata).read_text())
        self.assertNotIn("cache_inputs", (self.root / "text/learn.tsv").read_text())
        for name in ("cold", "warm"):
            self.assertEqual(self.results(name), self.results("text"))
        for name in ("select", "select-warm"):
            self.assertEqual(self.results(name), self.results("select-text"))

    def test_same_size_and_timestamp_changes(self):
        self.cached("before")
        for source, data, kind in (
            (self.model, "3 1\n3 0.75 4 0.25\n4 1\n5 1\n6 1\n1 1", "Model"),
            (self.data / "R.csr", "3 1\n4 1\n", "History"),
            (self.data / "R_full.csr", "6 1 2 1\n4 1 5 1\n", "History"),
        ):
            with self.subTest(source=source):
                stat = source.stat()
                source.write_text(data)
                self.assertEqual(source.stat().st_size, stat.st_size)
                os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                log = self.cached("changed")
                self.assertIn(f"{kind} cache wrote: {source}", log)
                self.assertEqual(log.count("cache hit:"), 4)
                self.command("expected", cached=False)
                self.assertEqual(self.results("changed"), self.results("expected"))

    def test_invalid_sources_never_replace_valid_entries(self):
        self.cached("before")
        history = self.data / "R.csr"
        for path, entry, bad, error in (
            (self.model, self.graph, "9 1\n" + "\n" * 5, str(self.model)),
            (history, self.history, "1 nan\n4 1\n", "nonnegative weight"),
            (history, self.history, "1 1 1 1\n4 1\n", "duplicate item"),
            (history, self.history, "2 1\n4 1\n", "invalid candidate"),
        ):
            with self.subTest(source=path, bad=bad):
                original, saved = path.read_bytes(), entry.read_bytes()
                path.write_text(bad)
                self.assertIn(error, self.cached("bad", success=False))
                self.assertEqual(entry.read_bytes(), saved)
                path.write_bytes(original)
        history.unlink()
        self.assertIn(str(history), self.cached("missing", success=False))

    def test_repair_damaged_matrix_files(self):
        self.cached("before")
        for path, kind in ((self.history, "History"), (self.graph, "Model")):
            pristine = path.read_bytes()
            for label, data in {
                "version": bytes(8) + pristine[8:],
                "rows": pristine[:8] + b"\xff" * 8 + pristine[16:],
                "nnz": pristine[:16] + b"\xff" * 8 + pristine[24:],
                "truncated": pristine[:-1],
                "trailing": pristine + b"!",
                "offset": pristine[:32] + b"\xff" * 8 + pristine[40:],
                "payload": pristine[:-9] + bytes([pristine[-9] ^ 1]) + pristine[-8:],
                "checksum": pristine[:-1] + bytes([pristine[-1] ^ 1]),
            }.items():
                with self.subTest(kind=kind, label=label):
                    path.write_bytes(data)
                    self.assertIn(f"{kind} cache wrote:", self.cached("repaired"))
                    self.assertEqual(path.read_bytes(), pristine)
                    self.assertEqual(self.results("before"), self.results("repaired"))

    def test_oversized_sparse_cache_is_repaired(self):
        self.cached("before")
        pristine = self.history.read_bytes()
        # A corrupt nnz and a matching length cannot justify more pairs than
        # could fit in the tiny source file, even if the row count matches.
        nnz = 1 << 16
        with self.history.open("r+b") as f:
            f.seek(16)
            f.write(nnz.to_bytes(8, sys.byteorder))
            f.truncate(len(pristine) + (nnz - 2) * 8)
        self.assertIn("History cache wrote:", self.cached("repaired"))
        self.assertEqual(self.history.read_bytes(), pristine)

    def test_concurrent_writers_and_empty_models(self):
        # All self loops in one model. Blank rows and duplicate edges in another.
        self.model.write_text("\n" * 6)
        self.model.with_name("second.model").write_text("2 1 2 2\n\n\n5 1\n\n\n")
        self.command("text", cached=False)
        names = [f"run{i}" for i in range(4)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.cached, names))
        self.assertEqual(self.cached("warm").count("cache hit:"), 6)
        self.assertEqual(sum(p.is_file() for p in self.cache.rglob("*")), 6)
        for name in [*names, "warm"]:
            self.assertEqual(self.results(name), self.results("text"))


if __name__ == "__main__":
    unittest.main()
