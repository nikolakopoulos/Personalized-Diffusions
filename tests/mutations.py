"""Run a bounded set of single-edit mutation tests on disposable copies of PerDif."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

# Each edit has one intended witness. Keep arithmetic changes in bounds so a
# crash cannot substitute for an assertion about the mathematical result.
CASES = [
    ("last outgoing edge wins", "properties", "diffusion/propagate.c",
     "dest[l] += row[l]", "dest[l] = row[l]", "p - f->landing"),
    ("drop pull diagonal", "properties", "diffusion/propagate.c",
     "sum[l] + src[l] * m->stay[i]", "sum[l]", "p - f->landing"),
    ("use first lane weights", "properties", "diffusion/batch.c",
     "double weight = theta[l * steps + t];", "double weight = theta[t];", "scores[user * f->n + j]"),
    ("halve seed mass", "properties", "diffusion/batch.c",
     "1.0 / h.count", "0.5 / h.count", "p - f->landing"),
    ("narrow ID boundary", "indices", "internal/model.h",
     "nodes - 1 <= UINT16_MAX", "nodes - 1 < UINT16_MAX", "pd_id_bytes("),
    ("sample cutoff", "dispatch", "diffusion/propagate.c",
     "active > PD_EDGE_SAMPLES / 4", "active >= PD_EDGE_SAMPLES / 4", "observed == path"),
    ("direction cutoff", "dispatch", "diffusion/propagate.c",
     "4 * active >= 3", "4 * active > 3", "observed == path"),
    ("ignore tied negatives", "api", "diffusion/walk.c",
     "scores[i] >= scores[0]", "scores[i] > scores[0]", "fabs(x - expected)"),
    ("exclude cutoff rank", "api", "diffusion/walk.c",
     "rank <= top_n", "rank < top_n", "fabs(x - expected)"),
    ("skip tile step zero", "api", "diffusion/tile.c",
     "candidates.ids[i] == seed ? theta[0] : 0", "0", "fabs(x - expected)"),
    ("accept stale projection mask", "projection", "optimization/projection.c",
     "support(x, n, threshold, 1) == *mask", "1", "!compare(x, prev, n, mode"),
    ("accept hull before a transfer", "hull", "optimization/hull.c",
     "if (gap <= tol)", "if (gap <= tol || *iterations == 0)", "slope >="),
    ("skip tie replay", "concurrency", "diffusion/batch.c",
     "if (ambiguous(pair->test[l].candidates, row))", "if (ambiguous(pair->test[l].candidates, row) && 0)", "reuse[i] =="),
]


def execute(tree, test):
    target = f"obj/{test}_test"
    # Force every dependency to rebuild even on coarse timestamp filesystems.
    subprocess.run(["make", "-s", "-B", "-j2", target], cwd=tree, check=True, timeout=120)
    return subprocess.run([tree / target], cwd=tree, capture_output=True, text=True, timeout=30)


def outcome(test, witness, run):
    if run.returncode == 0:
        return "survived"
    # Neither a build failure, unrelated assertion nor a timeout is a detection.
    if (test == "properties" and run.returncode == 1 and "seed=" in run.stderr
            and " failed " in run.stderr and witness in run.stderr):
        return "detected"
    if (run.returncode == -signal.SIGABRT and "assertion" in run.stderr.lower()
            and f"{test}.c" in run.stderr and witness in run.stderr):
        return "detected"
    raise RuntimeError(f"{test} exited unexpectedly ({run.returncode}): {run.stderr}")


def study(tree):
    for directory in ("src", "tests/unit", "include"):
        shutil.copytree(ROOT / directory, tree / directory)
    shutil.copyfile(ROOT / "Makefile", tree / "Makefile")
    for test in sorted({c[1] for c in CASES}):
        run = execute(tree, test)
        if run.returncode:
            raise RuntimeError(f"Unmodified {test} failed: {run.stderr}")

    results = []
    for name, test, file, before, after, witness in CASES:
        path = tree / "src" / file
        source = path.read_text()
        if source.count(before) != 1 or before == after:
            raise ValueError(f"Update mutation {name!r} for {file}")
        try:
            path.write_text(source.replace(before, after))
            result = outcome(test, witness, execute(tree, test))
        finally:
            path.write_text(source)
        print(f"{result:10s} {test:12s} {name}", flush=True)
        results.append(dict(name=name, test=test, file=file, before=before, after=after,
                            witness=witness, result=result))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", LC_ALL="C")
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    with tempfile.TemporaryDirectory(prefix="perdif-mutations-") as tmp:
        results = study(Path(tmp))
    detected = sum(r["result"] == "detected" for r in results)
    print(f"Detected {detected}/{len(results)} selected mutations")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    if detected != len(results):
        raise SystemExit("One or more mutations survived")


if __name__ == "__main__":
    main()
