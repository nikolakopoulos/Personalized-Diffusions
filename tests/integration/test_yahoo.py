"""Check the frozen Yahoo inputs, validation search, and published example commands."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("PERDIF_BIN_DIR", ROOT)).resolve()
DATA = ROOT / "data/in/yahoo"


class Yahoo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for line in (DATA / "SHA256SUMS").read_text().splitlines():
            digest, filename = line.split("  ", 1)
            checksum = hashlib.sha256()
            with (DATA / filename).open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    checksum.update(block)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Unexpected input file contents: {filename}")

    def run_yahoo(self, program, *options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = Path(tmp.name)
        subprocess.run(
            [BIN / program, f"-input_dir={DATA}", f"-output_dir={output}",
             "-usr_threads=2", *options],
            cwd=output, check=True, timeout=300,
        )
        return output

    def test_strategies(self):
        for strategy, expected in [("free", [0.5478, 0.2871, 0.3487]),
                                   ("dictionary", [0.5529, 0.2901, 0.3521])]:
            with self.subTest(strategy=strategy):
                out = self.run_yahoo("perdif_learn", "-max_walk=3", f"-strategy={strategy}")
                path = out / "predictions/selected.model.results"
                results = [row.split() for row in path.read_text().splitlines() if row]
                self.assertEqual(len(results), 7307 + 2)  # header, users, mean
                self.assertEqual(results[-1][0], "MEAN:")
                self.assertEqual(list(map(float, results[-1][1:])), expected)
                rows = (out / "model_parameters/selected.model.theta").read_text().splitlines()
                self.assertEqual(len(rows), 7307)
                for row in rows:
                    weights = list(map(float, row.split()))
                    self.assertEqual(len(weights), 4)
                    self.assertTrue(all(0 <= x <= 1 for x in weights))
                    self.assertAlmostEqual(sum(weights), 1.0, places=8)

    def test_validation(self):
        out = self.run_yahoo("perdif_mselect", "-max_walk=10")
        path = out / "model_parameters/3.0 0.5.model075.trend"
        rows = [list(map(float, r.split())) for r in path.read_text().splitlines()[1:]]
        self.assertEqual(len(rows), 11)
        for col, (step, score) in enumerate([(2, 0.5582), (3, 0.2719), (3, 0.3395)]):
            self.assertEqual(max(range(1, 11), key=lambda k: rows[k][col]), step)
            self.assertEqual(rows[step][col], score)


if __name__ == "__main__":
    unittest.main()
