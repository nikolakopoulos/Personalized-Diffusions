"""Check traversal, profiling and benchmark accounting on a tiny split."""
import json
import statistics
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
import test_cli

sys.path.insert(0, str(test_cli.ROOT / "benchmark"))
import systems


class Systems(unittest.TestCase):
    setUp = test_cli.PerDif.setUp
    command = test_cli.PerDif.command
    metadata = test_cli.PerDif.metadata

    def test_profile(self):
        for program in ("learn", "mselect"):
            with self.subTest(program=program):
                out = self.command(program)
                self.assertNotIn("Profile ", out)
                meta = self.out / (program + ".tsv")
                self.assertNotIn("traversal", self.metadata(meta))
                for traversal in ("push", "auto", "pull"):
                    out = self.command(program, "-profile", f"-traversal={traversal}")
                    times = systems.read_profile(out)
                    if program == "mselect":
                        self.assertEqual(times["fit"], 0)
                    self.assertEqual(self.metadata(meta)["traversal"], traversal)
                systems.read_profile(self.command(program, "-reference", "-profile"))
                self.command(program, "-traversal=push", "-reference", success=False)
                self.command(program, "-traversal=other", success=False)
                self.command(program, "-cache_inputs", success=False)

    def test_loading_budget(self):
        cache = f"-cache_dir={self.root / 'cache'}"
        # Without existing payloads only the split readers can overlap.
        out = self.command("learn", cache, "-input_threads=4", "-profile")
        self.assertIn("split_workers=2 checksum_workers=0", out)
        for program, budget, splits, checks in (
            ("learn", 3, 2, 1), ("learn", 64, 2, 2), ("mselect", 4, 1, 1),
        ):
            out = self.command(program, cache, f"-input_threads={budget}", "-profile")
            self.assertIn(f"split_workers={splits} checksum_workers={checks}", out)

    def study(self, reps, *options):
        path = self.root / "systems.json"
        proc = subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/systems.py", "--bin-dir",
             test_cli.BIN, "--input-dir", self.data, "--threads", "1", "3",
             "--json", path, "--reps", str(reps), *options],
            cwd=self.root, text=True, capture_output=True, timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(path.read_text())
        self.assertNotIn(str(self.root), path.read_text())
        self.assertGreater(report["cache_bytes"], 0)
        self.assertEqual(report["metrics"]["cycle.model"]["hr"], 1)
        self.assertEqual(report["requested_workers"], [1, 3])
        self.assertEqual(report["scaling"]["3"]["workers"], 1)
        loading = "--candidate-loading" in options
        modes = ("input-2", "input-4") if loading else ("push", "pull", "auto")
        self.assertEqual(set(report["scaling"]["1"]["checks"]), set(modes))
        for mode in modes:
            check = report["scaling"]["1"]["checks"][mode]["predictions/w0.pred"]
            self.assertEqual(check["values"], 9)
            self.assertEqual(check["changed_ranks"], 0)
        for run in report["scaling"].values():
            if not reps:
                self.assertEqual(run["samples"], [])
                self.assertEqual(run["medians"], {})
                continue
            for mode in run["profiles"]:
                for name in systems.TIMERS:
                    values = [s[name] for s in run["samples"] if s["mode"] == mode]
                    self.assertEqual(len(values), reps)
                    self.assertEqual(statistics.median(values), run["medians"][mode][name])
        return report

    def test_checks_only(self):
        report = self.study(0)
        self.assertNotIn("input_threads", report)
        self.assertIn("checks", report["cold"])
        for run in report["scaling"].values():
            for mode in systems.MODES:
                self.assertEqual(set(run["profiles"][mode]), set(systems.PHASES))

    def test_rotated_trials(self):
        for run in self.study(2)["scaling"].values():
            samples = run["samples"]
            self.assertEqual([s["mode"] for s in samples],
                             ["candidates", "push", "auto", "pull",
                              "push", "auto", "pull", "candidates"])

    def test_candidate_loading(self):
        modes = {"input-1": 1, "input-2": 2, "input-4": 4}
        for reps in (0, 3):
            report = self.study(reps, "--candidate-loading")
            self.assertEqual(report["input_threads"], modes)
            self.assertEqual(report["metadata"]["traversal"], "auto")
            self.assertEqual(report["metadata"]["cache_inputs"], "1")
            self.assertEqual(len(report["cache_sha256"]), 5)
            self.assertEqual(set(report["cold"]), set(modes))
            for cold in report["cold"].values():
                self.assertTrue(cold["checks"]["predictions/cycle.model.results"]["passed"])
            for run in report["scaling"].values():
                for mode, count in modes.items():
                    profile = run["profiles"][mode]
                    self.assertTrue(set(systems.LOADING_PHASES) <= profile.keys())
                    self.assertEqual(profile["split_workers"], min(2, count))
                    self.assertEqual(profile["checksum_workers"], max(0, count - 2))
                if reps:
                    self.assertEqual([s["mode"] for s in run["samples"]],
                                     ["input-1", "input-2", "input-4",
                                      "input-2", "input-4", "input-1",
                                      "input-4", "input-1", "input-2"])

    def test_loading_profile_checks_actual_parallelism(self):
        line = "Profile " + " ".join(f"{key}=0" for key in systems.LOADING_PHASES)
        with self.assertRaisesRegex(ValueError, "checksum_workers"):
            systems.read_profile(line + " split_workers=2 checksum_workers=1", loaders=4)

    @unittest.skipUnless((test_cli.BIN / "perdif_compare").is_file(), "benchmark target disabled")
    def test_full_precision(self):
        for solver in ("hull", "projected"):
            inputs = ["-input_threads=4"] if solver == "hull" else []
            for policy in ("auto", "pull"):
                proc = subprocess.run(
                    [test_cli.BIN / "perdif_compare", "traversal", f"-solver={solver}", *inputs,
                     f"-traversal={policy}", "-strategy=dictionary", "-max_walk=3",
                     f"-cache_dir={self.root / 'cache'}", "-cache_inputs",
                     f"-input_dir={self.data}"],
                    cwd=self.root, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("scores=9 max_abs_scores=0 ranks=3 changed_ranks=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
