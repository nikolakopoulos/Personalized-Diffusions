"""Check that broken measurements and unrelated crashes cannot pass the gates."""
from pathlib import Path
import signal
from subprocess import CompletedProcess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_coverage as coverage
import mutations


def groups():
    return {name: {key: [pct, 100] for key, pct in coverage.FLOORS.items()}
            for name in ("src/", "cli/", "total")}


class CoverageTests(unittest.TestCase):
    def test_independent_floors_before_rounding(self):
        data = groups()
        self.assertFalse(coverage.check(data))
        data["cli/"]["branches"] = [89999, 100000]
        data["src/"]["lines"] = [0, 0]
        data["total"]["functions"] = [187, 188]
        self.assertEqual(len(coverage.check(data)), 3)

    def test_relative_gate_with_different_denominators(self):
        data, prior = groups(), groups()
        prior["src/"]["lines"] = [98, 100]
        data["src/"]["lines"] = [195, 200]
        self.assertFalse(coverage.check(data, prior))
        data["src/"]["lines"] = [97499, 100000]
        self.assertEqual(len(coverage.check(data, prior)), 1)

    def test_scope(self):
        def entry(name):
            return dict(filename=str(coverage.ROOT / name),
                        summary={key: dict(covered=1, count=1) for key in coverage.FLOORS})
        file = entry("cli/cache.c")
        for files in ([], [file], [file, file], [entry("tests/unit/api.c")]):
            with self.subTest(files=files), self.assertRaises(ValueError):
                coverage.summarize(files)


class MutationTests(unittest.TestCase):
    def test_detect_only_targeted_failures(self):
        def run(code, message):
            return mutations.outcome("api", "fabs(", CompletedProcess([], code, stderr=message))
        self.assertEqual(run(0, ""), "survived")
        self.assertEqual(run(-signal.SIGABRT, "tests/unit/api.c:10: Assertion fabs(x) failed"), "detected")
        for code, message in ((-signal.SIGSEGV, ""), (-signal.SIGABRT, "other.c: Assertion failed"),
                              (1, "failed"), (-signal.SIGABRT, "api.c: Assertion ptr failed")):
            with self.assertRaises(RuntimeError):
                run(code, message)


if __name__ == "__main__":
    unittest.main()
