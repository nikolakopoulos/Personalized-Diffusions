"""Check the two-build benchmark on the standard CLI fixture."""
import json
import statistics
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import test_cli

sys.path.insert(0, str(test_cli.ROOT / "benchmark"))
import kernels


class Kernels(unittest.TestCase):
    setUp = test_cli.PerDif.setUp
    repeat_users = test_cli.PerDif.repeat_users

    def study(self, reps, *options, budget=3):
        # An A/A run exercises both roles without needing a historical checkout.
        path = self.root / "kernels.json"
        proc = subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/kernels.py", "--baseline-bin-dir",
             test_cli.BIN, "--bin-dir", test_cli.BIN, "--input-dir", self.data, "--threads",
             "1", str(budget), "--json", path, "--reps", str(reps), *options],
            cwd=self.root, text=True, capture_output=True, timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn(str(self.root), path.read_text())
        report = json.loads(path.read_text())
        self.assertEqual(set(report["binary_sha256"]), {"baseline", "candidate"})
        self.assertEqual(report["requested_workers"], [1, budget])
        self.assertEqual(report["input_threads"], 4)
        self.assertEqual(report["metadata"]["traversal"], "auto")
        self.assertEqual(report["metadata"]["solver"], "hull")
        self.assertEqual(len(report["cache_sha256"]), 5)
        self.assertIn("checks", report["cold"])
        self.assertEqual(set(report["scaling"]["1"]["checks"]), {"candidate"})
        self.assertEqual(set(report["scaling"][str(budget)]["checks"]), {"baseline", "candidate"})
        return report

    def test_alternating_pairs(self):
        self.repeat_users(25)
        report = self.study(2)
        self.assertNotIn("candidate_options", report)
        self.assertEqual(report["reuse_tiles"], 8)
        self.assertEqual(report["metadata"]["max_walk"], "3")
        for run in report["scaling"].values():
            a, b = run["profiles"]["baseline"], run["profiles"]["candidate"]
            self.assertEqual(a["tiles"], b["tiles"])
            self.assertEqual(a["tiles"]["walks"], 3)
            self.assertEqual(a["reuse"], b["reuse"])
            for checks in run["checks"].values():
                self.assertTrue(all(c["passed"] for c in checks.values()))
                scores = checks["predictions/w0.pred"]
                self.assertEqual(scores["values"], 100)
                self.assertEqual(scores["changed_ranks"], 0)
                self.assertEqual(scores["max_abs_error"], 0)
            samples = run["samples"]
            self.assertEqual([(s["trial"], s["mode"]) for s in samples],
                             [(1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline")])
            for mode, medians in run["medians"].items():
                for key in ("input_s", "compute_s", "wall_s"):
                    values = [s[key] for s in samples if s["mode"] == mode]
                    self.assertEqual(statistics.median(values), medians[key])
            for key in ("compute_s", "wall_s"):
                t = run["medians"]["candidate"][key]
                expected = run["medians"]["baseline"][key] / t if t else None
                self.assertEqual(run["speedup"][key], expected)

    def test_checks_only(self):
        report = self.study(0, "--max-walk", "2", "--tiles", "1")
        self.assertEqual(report["reuse_tiles"], 1)
        self.assertEqual(report["metadata"]["max_walk"], "2")
        for run in report["scaling"].values():
            self.assertEqual(run["profiles"]["candidate"]["tiles"]["count"], 3)
            self.assertEqual(run["samples"], [])
            self.assertEqual(run["medians"], {})
            self.assertEqual(run["speedup"], {})

    def test_candidate_options(self):
        self.repeat_users(25)
        # At width 16 the fixture has only two scheduling groups.
        report = self.study(2, "--batch-width", "auto", "--push-kernel", "native",
                            "--pull-kernel", "portable", budget=2)
        opts = report["candidate_options"]
        self.assertIn(opts["sparse_backend"], ("portable", "neon", "avx2", "avx512"))
        self.assertEqual(opts, dict(batch_width="auto", push_kernel="native",
                                    pull_kernel="portable", sparse_backend=opts["sparse_backend"]))
        self.assertTrue(opts.keys().isdisjoint(report["metadata"]))
        for run in report["scaling"].values():
            scores = run["checks"]["candidate"]["predictions/w0.pred"]
            self.assertEqual(scores["values"], 100)
            self.assertTrue(scores["passed"])
        partial = self.study(0, "--batch-width", "16", budget=2)
        self.assertEqual(partial["candidate_options"],
                         dict(batch_width="16", sparse_backend=opts["sparse_backend"]))

    def test_rejects_changed_kernel_metadata(self):
        launch = kernels.systems.launch
        args = SimpleNamespace(input_dir=self.data, threads=[1], max_walk=3, tiles=8, reps=1,
                               push_kernel="portable")
        binaries = dict(baseline=test_cli.BIN / "perdif_learn", candidate=self.root / "candidate")

        def altered(binary, *args, **kwargs):
            self.assertEqual("push_kernel" in kwargs, binary == binaries["candidate"])
            run = launch(binaries["baseline"], *args, **kwargs)
            if binary == binaries["candidate"] and not kwargs["profile"]:
                run[0]["push_kernel"] = "auto"
            return run

        with patch.object(kernels.systems, "launch", altered):
            with self.assertRaisesRegex(ValueError, "incorrect sparse kernel options for candidate"):
                kernels.run(args, binaries, self.root)

    def test_rejects_changed_candidate_score(self):
        launch = kernels.systems.launch
        args = SimpleNamespace(input_dir=self.data, threads=[1], max_walk=3, tiles=8, reps=0)
        binaries = dict(baseline=test_cli.BIN / "perdif_learn", candidate=self.root / "candidate")

        def altered(binary, data, cache, dest, *args, **kwargs):
            run = launch(binaries["baseline"], data, cache, dest, *args, **kwargs)
            if binary == binaries["candidate"]:
                scores = dest / "predictions/w0.pred"
                first, rest = scores.read_text().split(" ", 1)
                scores.write_text(f"{float(first) + 1e-10:.10f} {rest}")
            return run

        with patch.object(kernels.systems, "launch", altered):
            with self.assertRaisesRegex(ValueError, "w0.pred"):
                kernels.run(args, binaries, self.root)


if __name__ == "__main__":
    unittest.main()
