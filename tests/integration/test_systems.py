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

    def study(self, reps):
        path = self.root / "systems.json"
        proc = subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/systems.py", "--bin-dir",
             test_cli.BIN, "--input-dir", self.data, "--threads", "1", "3",
             "--json", path, "--reps", str(reps)],
            cwd=self.root, text=True, capture_output=True, timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(path.read_text())
        self.assertNotIn(str(self.root), path.read_text())
        self.assertGreater(report["cache_bytes"], 0)
        self.assertEqual(report["metrics"]["cycle.model"]["hr"], 1)
        self.assertEqual(report["requested_workers"], [1, 3])
        self.assertEqual(report["scaling"]["3"]["workers"], 1)
        for mode in ("push", "pull", "auto"):
            check = report["scaling"]["1"]["checks"][mode]["predictions/w0.pred"]
            self.assertEqual(check["values"], 9)
            self.assertEqual(check["changed_ranks"], 0)
        return report["scaling"]

    def test_checks_only(self):
        for run in self.study(0).values():
            self.assertEqual(run["samples"], [])
            self.assertEqual(run["medians"], {})
            for mode in systems.MODES:
                self.assertEqual(set(run["profiles"][mode]), set(systems.PHASES))

    def test_rotated_trials(self):
        for run in self.study(2).values():
            samples = run["samples"]
            self.assertEqual([s["mode"] for s in samples],
                             ["candidates", "push", "auto", "pull",
                              "push", "auto", "pull", "candidates"])
            for mode in systems.MODES:
                for name in systems.TIMERS:
                    values = [s[name] for s in samples if s["mode"] == mode]
                    self.assertEqual(statistics.median(values), run["medians"][mode][name])

    @unittest.skipUnless((test_cli.BIN / "perdif_compare").is_file(), "benchmark target disabled")
    def test_full_precision(self):
        for solver in ("hull", "projected"):
            for policy in ("auto", "pull"):
                proc = subprocess.run(
                    [test_cli.BIN / "perdif_compare", "traversal", f"-solver={solver}",
                     f"-traversal={policy}", "-strategy=dictionary", "-max_walk=3",
                     f"-cache_dir={self.root / 'cache'}", "-cache_inputs", f"-input_dir={self.data}"],
                    cwd=self.root, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("scores=9 max_abs_scores=0 ranks=3 changed_ranks=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
