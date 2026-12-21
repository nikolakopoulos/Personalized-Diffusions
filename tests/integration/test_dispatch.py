"""Exercise the sparse kernel comparison and synthetic hardware study."""
import csv
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import test_cli

sys.path.insert(0, str(test_cli.ROOT / "benchmark"))
import hardware

DRIVER = test_cli.BIN / ("obj/hardware" if test_cli.BIN == test_cli.ROOT else "perdif_hardware")


class Dispatch(unittest.TestCase):
    setUp = test_cli.PerDif.setUp
    repeat_users = test_cli.PerDif.repeat_users

    def compare(self, mode, *args, success=True):
        run = subprocess.run(
            [test_cli.BIN / "perdif_compare", mode, "-dataset=toy", *args],
            cwd=self.root, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(run.returncode, 0 if success else 1, run.stdout + run.stderr)
        return run.stdout

    def test_hardware_comparison(self):
        self.repeat_users(35)
        for width, traversal, extra in (("8", "push", []), ("auto", "pull", ["-reuse_walks"]),
                                        ("16", "auto", ["-reuse_tiles=2", "-bpr_fit"])):
            with self.subTest(width=width):
                result = self.compare("hardware", "-strategy=dictionary", "-solver=hull",
                                      f"-batch_width={width}", f"-traversal={traversal}",
                                      "-push_kernel=native", "-pull_kernel=portable", *extra)
                fields = dict(token.split("=") for token in result.split() if "=" in token)
                self.assertEqual(fields["reference"], "portable8")
                self.assertEqual(fields["batch_width"], width)
                self.assertEqual(fields["tiles"], "2" if "-reuse_tiles=2" in extra else "0")
                self.assertEqual((fields["scores"], fields["ranks"], fields["changed_ranks"]),
                                 ("140", "35", "0"))
                for name in ("theta", "mu", "scores"):
                    self.assertLessEqual(float(fields["max_abs_" + name]), 1e-12)
        self.compare("hardware", "-reference", success=False)
        self.compare("learn", "-batch_width=16", success=False)

    def test_balanced_launches(self):
        path = self.root / "hardware.csv"
        subprocess.run(
            [sys.executable, "-B", test_cli.ROOT / "benchmark/hardware.py", "--binary", DRIVER,
             "--sizes", "129", "--degree", "8", "--steps", "16", "--block-rows", "32",
             "--reps", "2", "--csv", path],
            cwd=self.root, stdout=subprocess.DEVNULL, check=True, timeout=30,
        )
        with path.open() as f:
            rows = list(csv.DictReader(f))
        launches = [[(r["frontier"], r["traversal"], r["backend"], r["width"]) for r in rows
                     if r["trial"] == trial and r["reverse"] == reverse]
                    for trial, reverse in (("1", "0"), ("2", "1"))]
        self.assertEqual(launches[0], launches[1][::-1])
        self.assertEqual(len(rows), 2 * len(launches[0]))
        self.assertIn(("sparse", "push", "portable", "1"), launches[0])
        self.assertIn(("dense", "pull", "portable", "16"), launches[0])
        self.assertEqual({r["backend"] for r in rows if int(r["partition_bytes"])},
                         {"destination", "tiled", "reordered"})

    def test_automatic_push_at_sampling_boundary(self):
        # Exercise the first eligible size and an uneven last bin, with
        # sparse and dense input. The C driver verifies every query.
        for n in (4096, 4159):
            _, cases = hardware.collect(DRIVER, n, 4, 2, 256, False)
            for frontier in ("sparse", "dense"):
                self.assertIn((frontier, "push", "auto", 8), cases)

    def test_rejects_incomplete_or_duplicate_study(self):
        rows = subprocess.check_output([DRIVER, "129", "8", "16", "32"], text=True).splitlines()
        for broken in (rows[:-1], rows + rows[-1:]):
            with patch.object(subprocess, "check_output", return_value="\n".join(broken)):
                with self.assertRaisesRegex(SystemExit, "missing, duplicate"):
                    hardware.collect(DRIVER, 129, 8, 16, 32, False)


if __name__ == "__main__":
    unittest.main()
