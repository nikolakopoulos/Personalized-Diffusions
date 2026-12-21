"""Check the paired walk reuse benchmark with the standard CLI fixture."""
import json
import statistics
import subprocess
import sys
import unittest
from itertools import permutations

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
        modes = {"fresh", "reuse", "tiled"} if "--tiles" in options else {"fresh", "reuse"}
        for run in report["scaling"].values():
            self.assertEqual(set(run["profiles"]), modes)
            for profile in run["profiles"].values():
                self.assertEqual(profile["checksum_workers"], 2)
            for mode in modes - {"fresh"}:
                self.assertEqual(run["profiles"][mode]["score"], 0)
                for check in run["checks"][mode].values():
                    self.assertTrue(check["passed"])
        return report

    def test_paired_trials(self):
        self.repeat_users(11)
        report = self.study(2)
        self.assertNotIn("reuse_tiles", report)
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

    def test_tiled_trials(self):
        self.repeat_users(25)
        report = self.study(6, "--tiles", "2")
        self.assertEqual(report["reuse_tiles"], 2)
        for run in report["scaling"].values():
            tiles = run["tiled"]
            self.assertTrue(1 <= tiles["workers"] <= run["workers"])
            self.assertEqual(tiles["counts"], run["counts"])
            self.assertEqual(tiles["walks"], 3)
            self.assertIn(tiles["count"], (2, 3))
            self.assertEqual(tiles["peak_bytes"], 8 * 6 * 3 * (2 if tiles["count"] == 2 else 1))
            scores = run["checks"]["tiled"]["predictions/w0.pred"]
            self.assertEqual(scores["values"], 100)
            self.assertEqual(scores["changed_ranks"], 0)
            samples = run["samples"]
            orders = [tuple(s["mode"] for s in samples if s["trial"] == n) for n in range(1, 7)]
            self.assertCountEqual(orders, permutations(("fresh", "reuse", "tiled")))
            for key in ("compute_s", "wall_s"):
                t = statistics.median(s[key] for s in samples if s["mode"] == "tiled")
                self.assertEqual(t, run["medians"]["tiled"][key])
                for mode in ("fresh", "reuse"):
                    expected = run["medians"][mode][key] / t if t else None
                    self.assertEqual(tiles["speedup"][mode][key], expected)

    def test_tiled_checks_only(self):
        # Three targets, two eligible. Each model needs its own two walks.
        (self.data / "R_full.csr").write_text("1 1\n4 1 5 1\n4 1 6 1\n")
        (self.data / "selected_item_models/second.model").write_text(test_cli.MODEL)
        self.repeat_users(27)
        report = self.study(0, "--tiles", "1", "--max-walk", "2", "--pairwise")
        for run in report["scaling"].values():
            tiles = run["tiled"]
            self.assertEqual(tiles["counts"]["history"], 18)
            self.assertEqual(tiles["walks"], 4)
            self.assertEqual(tiles["count"], 4)
            self.assertEqual(tiles["peak_bytes"], 8 * 6 * 2)
            self.assertEqual(tiles["speedup"], {})
            self.assertEqual(run["samples"], [])

    def test_no_eligible_tiles(self):
        (self.data / "R_full.csr").write_bytes((self.data / "R.csr").read_bytes())
        for run in self.study(0, "--tiles", "8")["scaling"].values():
            tiles = run["tiled"]
            self.assertEqual(tiles["counts"]["history"], 3)
            self.assertEqual((tiles["count"], tiles["walks"], tiles["peak_bytes"]), (0, 0, 0))

    def test_tile_profile_validation(self):
        meta = dict(items="6", max_walk="2")
        for row in ("", "Tiles count=2 walks=1 peak_bytes=96", "Tiles count=1 walks=2 peak_bytes=96",
                    "Tiles count=1 walks=3 peak_bytes=288", "Tiles count=1 walks=1 peak_bytes=95"):
            with self.assertRaisesRegex(ValueError, "tile"):
                reuse.systems.read_tiles(row, 2, meta)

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
        self.repeat_users(25)
        for solver in ("projected", "hull"):
            for flags in ([], ["-reuse_tiles=2"]):
                proc = subprocess.run(
                    [test_cli.BIN / "perdif_compare", "reuse", f"-solver={solver}", *flags,
                     "-traversal=auto", "-strategy=dictionary", "-max_walk=3",
                     f"-input_dir={self.data}"],
                    cwd=self.root, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("scores=100 ", proc.stdout)
                self.assertIn("ranks=25 changed_ranks=0", proc.stdout)
                if flags:
                    self.assertRegex(proc.stdout, r"\btiles=[23]\b")
                    self.assertRegex(proc.stdout, r"\bwalks=3\b")


if __name__ == "__main__":
    unittest.main()
