"""Check the paired walk reuse benchmark with the standard CLI fixture."""
import json
import statistics
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
import test_cli

sys.path.insert(0, str(test_cli.ROOT / "benchmark"))
import reuse


class Reuse(unittest.TestCase):
    setUp = test_cli.PerDif.setUp
    repeat_users = test_cli.PerDif.repeat_users

    def study(self, reps, *options):
        path = self.root / "reuse.json"
        proc = subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/reuse.py", "--bin-dir",
             test_cli.BIN, "--input-dir", self.data, "--threads", "1", "3",
             "--json", path, "--reps", str(reps), *options],
            cwd=self.root, text=True, capture_output=True, timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn(str(self.root), path.read_text())
        report = json.loads(path.read_text())
        self.assertEqual(report["requested_workers"], [1, 3])
        self.assertEqual(report["input_threads"], 4)
        self.assertEqual(report["metadata"]["traversal"], "auto")
        self.assertEqual(report["metadata"]["cache_inputs"], "1")
        self.assertEqual(report["scaling"]["1"]["counts"], report["scaling"]["3"]["counts"])
        for run in report["scaling"].values():
            self.assertEqual(set(run["profiles"]), {"fresh", "reuse"})
            self.assertEqual(run["profiles"]["reuse"]["score"], 0)
            for profile in run["profiles"].values():
                self.assertEqual(profile["checksum_workers"], 2)
            for check in run["checks"]["reuse"].values():
                self.assertTrue(check["passed"])
        return report

    def test_paired_trials(self):
        self.repeat_users(11)
        report = self.study(2)
        self.assertEqual(report["metadata"]["solver"], "hull")
        self.assertEqual(report["scaling"]["3"]["workers"], 2)
        for run in report["scaling"].values():
            self.assertEqual(run["counts"]["history"], 0)
            self.assertGreater(run["counts"]["applied"], 0)
            check = run["checks"]["reuse"]["predictions/w0.pred"]
            self.assertEqual(check["values"], 44)
            self.assertEqual(check["changed_ranks"], 0)
            samples = run["samples"]
            self.assertEqual([(s["trial"], s["mode"]) for s in samples],
                             [(1, "fresh"), (1, "reuse"), (2, "reuse"), (2, "fresh")])
            for mode, medians in run["medians"].items():
                for key in ("input_s", "compute_s", "wall_s"):
                    values = [s[key] for s in samples if s["mode"] == mode]
                    self.assertEqual(statistics.median(values), medians[key])
            for key in ("compute_s", "wall_s"):
                t = run["medians"]["reuse"][key]
                expected = run["medians"]["fresh"][key] / t if t else None
                self.assertEqual(run["speedup"][key], expected)

    def test_checks_only_with_fallback(self):
        # One user lacks the validation item in each model.
        (self.data / "R_full.csr").write_text("1 1\n4 1 5 1\n4 1 6 1\n")
        (self.data / "selected_item_models/second.model").write_text(test_cli.MODEL)
        report = self.study(0, "--solver", "projected", "--pairwise", "--max-walk", "2")
        self.assertEqual(report["metadata"]["solver"], "projected")
        self.assertEqual(report["metadata"]["loss"], "pairwise")
        self.assertEqual(report["metadata"]["max_walk"], "2")
        for run in report["scaling"].values():
            self.assertEqual(run["counts"]["history"], 2)
            self.assertEqual(sum(run["counts"].values()), 6)
            self.assertEqual(run["samples"], [])
            self.assertEqual(run["medians"], {})
            self.assertEqual(run["speedup"], {})

    def test_only_score_roundoff_is_allowed(self):
        meta = dict(max_walk="1", users="1", model_0="toy", test_candidates="2")
        left, right = self.root / "fresh", self.root / "reuse"
        for path in (left, right):
            path.mkdir()
            (path / "toy.results").write_text("same\n")
            (path / "toy.theta").write_text("0.5 0.5\n")
            (path / "toy.mu").write_text("0.5\n")
            (path / "toy.pred").write_text("0.4000000001 0.4\n")
        (right / "toy.pred").write_text("0.4000000002 0.4\n")
        reuse.check_scores(left, right, meta)
        for row in ("0.4 0.4", "0.4000000003 0.4"):
            (right / "toy.pred").write_text(row + "\n")
            with self.assertRaisesRegex(ValueError, "toy.pred"):
                reuse.check_scores(left, right, meta)
        (right / "toy.pred").write_text("0.4000000001 0.4\n")
        (right / "toy.theta").write_text("0.5000000001 0.4999999999\n")
        with self.assertRaisesRegex(ValueError, "toy.theta"):
            reuse.check_scores(left, right, meta)

    @unittest.skipUnless((test_cli.BIN / "perdif_compare").is_file(), "benchmark target disabled")
    def test_full_precision(self):
        for solver in ("projected", "hull"):
            proc = subprocess.run(
                [test_cli.BIN / "perdif_compare", "reuse", f"-solver={solver}", "-traversal=auto",
                 "-strategy=dictionary", "-max_walk=3", f"-input_dir={self.data}"],
                cwd=self.root, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("scores=9 ", proc.stdout)
            self.assertIn("ranks=3 changed_ranks=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
