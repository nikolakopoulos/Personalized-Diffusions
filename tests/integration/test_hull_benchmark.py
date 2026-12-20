"""Check the paired production benchmark without requiring the Yahoo data."""
import json
import statistics
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
import test_cli

sys.path.insert(0, str(test_cli.ROOT / "benchmark"))
import hull


class HullBenchmark(unittest.TestCase):
    setUp = test_cli.PerDif.setUp

    def run_study(self, *args):
        path = self.root / "report.json"
        proc = subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/hull.py",
             "--bin-dir", test_cli.BIN, "--input-dir", self.data, "--threads", "3",
             "--json", path, *args],
            cwd=self.root, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(path.read_text())
        self.assertEqual(report["requested_workers"], 3)
        self.assertEqual(report["workers"], 1)
        for name in hull.SOLVERS:
            stats = report["results"][name]
            self.assertEqual(stats["fits"], 3)
            self.assertEqual(stats["metrics"]["cycle.model"]["hr"], 1)
            self.assertLessEqual(stats["max_feasibility"], hull.TOL)
        return report

    def test_check_only(self):
        report = self.run_study("--reps", "0", "--pairwise", "--strategy", "hk")
        self.assertEqual(report["samples"], [])
        self.assertEqual(report["medians"], {})
        self.assertEqual(report["metadata"]["loss"], "pairwise")
        self.assertEqual(report["metadata"]["strategy"], "hk")

    def test_timings(self):
        report = self.run_study("--reps", "2")
        self.assertEqual([s["solver"] for s in report["samples"]],
                         ["projected", "hull", "hull", "projected"])
        self.assertEqual(report["results"]["hull"]["fallbacks"], 0)
        self.assertLessEqual(report["results"]["hull"]["max_gap"], hull.TOL)
        for field in ("input_s", "compute_s", "wall_s"):
            for name in hull.SOLVERS:
                values = [s[field] for s in report["samples"] if s["solver"] == name]
                self.assertEqual(report["medians"][name][field], statistics.median(values))
            if field != "input_s" and report["medians"]["hull"][field]:
                self.assertEqual(report["speedup"][field], report["medians"]["projected"][field]
                                 / report["medians"]["hull"][field])

    def test_certificate_and_fallback_accounting(self):
        self.params.mkdir(parents=True)
        self.pred.mkdir()
        (self.params / "cycle.model.theta").touch()
        (self.pred / "cycle.model.results").write_text("MEAN:\t1\t1\t1\n")
        diag = self.params / "cycle.model.diagnostics.tsv"
        header = ("user\titerations\tprojections_reused\treason\tmax_change\tobjective\t"
                  "dual_gap\tfeasibility\tsolver\ttransfers\n")
        meta = dict(users="1", model_0="cycle.model")
        diag.write_text(header + "0\t40\t30\ttolerance\t0\t1\t1e-8\t0\tprojected\t4096\n")
        _, stats = hull.inspect(self.out, "hull", meta)
        self.assertEqual(stats["fallbacks"], 1)
        self.assertEqual(stats["transfers"], 4096)
        for gap, violation in (("1e-8", "0"), ("0", "1e-6"), ("nan", "0")):
            diag.write_text(header + f"0\t1\t0\tgap\t0.5\t1\t{gap}\t{violation}\thull\t1\n")
            with self.assertRaises(ValueError):
                hull.inspect(self.out, "hull", meta)


if __name__ == "__main__":
    unittest.main()
