"""Exercise the experimental C solvers and timing report on a six-item split."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
from test_cli import BIN, MODEL, ROOT

sys.path.insert(0, str(ROOT / "benchmark"))
import solvers


class SolverBenchmark(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "input"
        models = self.data / "selected_item_models"
        models.mkdir(parents=True)
        (models / "cycle.model").write_text(MODEL)
        (self.data / "R.csr").write_text("1 1\n4 1\n4 1")
        (self.data / "R_full.csr").write_text("1 1 2 1\n4 1 5 1\n4 1 6 1\n")
        # Five candidates exercise the reduced fitting path at K=3.
        (self.data / "CV.csr").write_text("1 2 2 5 3 6\n" + "1 4 2 1 3 1\n1 5 2 2 3 2\n" * 2)
        (self.data / "TestSet.csr").write_text("1 3 2 6 3 2\n1 4 2 1 3 1\n1 5 2 2 3 3")

    def command(self, *args, strategy="dictionary", k=3, offset=0, tol="1e-8", success=True):
        env = dict(os.environ, **solvers.yahoo.BLAS_ENV, PERDIF_SOLVER_OFFSET=str(offset),
                   PERDIF_GAP_TOL=tol)
        run = subprocess.run(
            [BIN / "perdif_solvers", f"-input_dir={self.data}", f"-strategy={strategy}",
             f"-max_walk={k}", *args], env=env, cwd=self.root, capture_output=True,
            text=True, timeout=30,
        )
        self.assertEqual(run.returncode, 0 if success else 1, run.stdout + run.stderr)
        return run.stdout

    def test_solver_results(self):
        for strategy, k in (("dictionary", 3), ("hk", 1), ("ppr", 29)):
            for flags in ([], ["-bpr_fit"]):
                with self.subTest(strategy=strategy, k=k, flags=flags):
                    output = self.command(*flags, strategy=strategy, k=k)
                    results, times = solvers.parse(output)
                    self.assertEqual(set(results), {"baseline", "gap", "active", "hull"})
                    for name, row in results.items():
                        self.assertEqual(row["users"], 3)
                        self.assertTrue(0 <= row["changed_ranks"] <= 3)
                        self.assertEqual(row["changed_hits"], 0)  # All candidates fit in the top 10.
                        self.assertEqual(row["hr"], 1)
                        for key in ("arhr", "ndcg"):
                            self.assertTrue(0 < row[key] <= 1)
                        for key in ("fallbacks", "gap_stops"):
                            self.assertTrue(0 <= row[key] <= 3)
                        self.assertGreaterEqual(row["max_gap"], 0)
                        if name in ("active", "hull") and not row["fallbacks"]:
                            self.assertLessEqual(row["max_gap"], 1e-12)
                            self.assertLessEqual(row["max_loss_increase"], 1e-10)
                        for key in ("fit_s", "score_s", "walk_s", "compute_s"):
                            self.assertGreaterEqual(times[name][key], 0)
                    for key in ("changed_ranks", "fallbacks", "max_loss_increase", "max_score_delta"):
                        self.assertEqual(results["baseline"][key], 0)

    def test_second_model_and_partial_block(self):
        first, _ = solvers.parse(self.command())
        (self.data / "selected_item_models/another.model").write_text(MODEL)
        both, _ = solvers.parse(self.command(offset=3))
        for solver, row in both.items():
            for key in ("users", "steps", "vertices", "changed_ranks", "fallbacks"):
                self.assertEqual(row[key], 2 * first[solver][key])
            for key in ("hr", "arhr", "ndcg", "max_gap", "max_score_delta"):
                self.assertAlmostEqual(row[key], first[solver][key])

    def test_loose_tolerance_stops_gap_solver_early(self):
        results, _ = solvers.parse(self.command(tol="10"))
        self.assertGreater(results["gap"]["gap_stops"], 0)
        self.assertLess(results["gap"]["steps"], results["baseline"]["steps"])

    def test_unreachable_candidates(self):
        (self.data / "selected_item_models/cycle.model").write_text("\n" * 6)
        results, _ = solvers.parse(self.command())
        for row in results.values():
            self.assertEqual(row["flat"], 3)
            self.assertEqual(row["max_gap"], 0)
            self.assertEqual(row["max_theta_delta"], 0)
            self.assertAlmostEqual(row["arhr"], 1 / 3)  # Both tied negatives rank first.

    def test_bad_options(self):
        for options in (dict(strategy="free"), dict(strategy="single-best"), dict(k=0),
                        dict(k=30), dict(offset=4), dict(tol="nan"), dict(tol="0")):
            with self.subTest(options=options):
                self.command(**options, success=False)

    def test_reject_invalid_solver_rows(self):
        output = self.command()
        for bad in (output.replace("solver=gap", "solver=baseline"),
                    output.replace("solver=gap", "missing=gap"),
                    output.replace("solver=gap", "solver=gap fit_s=1"),
                    output.replace("solver=gap", "solver=gap extra=nan"),
                    output.replace("solver=gap", "solver=gap extra_s=-1")):
            with self.assertRaises(ValueError):
                solvers.parse(bad)

    def test_python_report(self):
        path = self.root / "report.json"
        for reps in (0, 4):
            run = subprocess.run(
                [sys.executable, "-B", ROOT / "benchmark/solvers.py", "--bin-dir", BIN,
                 "--input-dir", self.data, "--cache-dir", self.root / "cache", "--pairwise",
                 "--reps", str(reps), "--gap-tol", "1e-7", "--json", path],
                cwd=self.root, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads(path.read_text())
            self.assertEqual(report["gap_tol"], 1e-7)
            self.assertEqual([s["offset"] for s in report["samples"]], list(range(reps)))
            if not reps:
                self.assertEqual(report["medians"], {})
                expected = report["results"]
                continue
            self.assertEqual(report["results"], expected)
            for solver in solvers.SOLVERS:
                self.assertNotIn("fit_s", report["results"][solver])
                times = [s["timings"][solver]["fit_s"] for s in report["samples"]]
                medians = report["medians"][solver]
                self.assertEqual(medians["fit_s"], statistics.median(times))
                totals = []
                for sample in report["samples"]:
                    t = sample["timings"][solver]
                    self.assertAlmostEqual(t["compute_s"], t["fit_s"] + t["score_s"] + t["walk_s"])
                    totals.append(t["compute_s"])
                self.assertEqual(medians["compute_s"], statistics.median(totals))
                if medians["compute_s"]:
                    baseline = report["medians"]["baseline"]["compute_s"]
                    self.assertEqual(medians["compute_speedup"], baseline / medians["compute_s"])


if __name__ == "__main__":
    unittest.main()
