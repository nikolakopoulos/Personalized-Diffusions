"""Compare the reference and optimized PerDif commands on identical inputs."""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = {"free": 3, "dictionary": 3, "validation": 10}
MODES = {"off": ("reference", "optimized"),
         "warm": ("reference", "cached"),
         "both": ("reference", "optimized", "cached")}
BLAS_ENV = {"OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=ROOT, help="directory containing the commands")
    p.add_argument("--input-dir", type=Path, default=ROOT / "data/in/yahoo")
    p.add_argument("--threads", type=int, default=1, help="CLI workers (default 1)")
    p.add_argument("--reps", type=int, default=5, help="timed passes per mode, zero for checks only")
    p.add_argument("--workload", choices=["all", *WORKLOADS], default="all")
    p.add_argument("--cache", choices=MODES, default="both",
                   help="compare reference against optimized text, warm cache, or both (default)")
    p.add_argument("--cache-dir", type=Path, help="reuse a persistent cache across invocations")
    p.add_argument("--check-scores", action="store_true", help="also check untimed -save_vals output")
    p.add_argument("--atol", type=float, default=1e-8, help="absolute tolerance for theta, mu and scores")
    p.add_argument("--json", type=Path, help="write metadata, checks, samples and medians")
    p.add_argument("--log-dir", type=Path, help="write stdout and stderr from each CLI invocation")
    args = p.parse_args()
    if args.threads < 1 or args.reps < 0 or not math.isfinite(args.atol) or args.atol < 0:
        p.error("need positive threads, nonnegative repetitions and a finite nonnegative tolerance")
    return args


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(folder):
    manifest = folder / "SHA256SUMS"
    if not manifest.exists():
        return None
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(folder / name) != expected:
            raise ValueError(f"input checksum mismatch for {name}")
    return digest(manifest)


def compare_matrix(a, b, rows, width):
    # Streaming keeps the Python check independent of the number of users.
    delta = dict(values=rows * width, changed_rows=0, max_abs_error=0.0)
    scores = a.suffix == ".pred"
    if scores:
        delta["changed_ranks"] = 0
    count = 0
    with a.open("rb") as f, b.open("rb") as g:
        for count, (left, right) in enumerate(zip_longest(f, g), 1):
            if left is None or right is None:
                raise ValueError(f"{a.name}: different row counts")
            x = list(map(float, left.split()))
            y = x if left == right else list(map(float, right.split()))
            for row in (x,) if y is x else (x, y):
                if len(row) != width or not all(map(math.isfinite, row)):
                    raise ValueError(f"{a.name}: invalid row {count}")
            if x == y:
                continue
            delta["changed_rows"] += 1
            error = max(abs(u - v) for u, v in zip(x, y))
            delta["max_abs_error"] = max(delta["max_abs_error"], error)
            if scores:
                # Count the positive itself once. Tied negatives rank ahead of it.
                delta["changed_ranks"] += (sum(v >= x[0] for v in x) != sum(v >= y[0] for v in y))
    if count != rows:
        raise ValueError(f"{a.name}: expected {rows} rows, found {count}")
    return delta


def compare(reference, other, meta, validation, scores, atol):
    k, users = int(meta["max_walk"]), int(meta["users"])
    widths = {} if validation else {".theta": k + 1, ".mu": k}
    if scores:
        widths[".pred"] = int(meta["validation_candidates" if validation else "test_candidates"])
    metrics = ".trend" if validation else ".results"
    models = sum(key.startswith("model_") for key in meta)
    checks = {}
    for suffix in [metrics, *widths]:
        files = sorted(p.relative_to(reference) for p in reference.rglob("*" + suffix))
        actual = sorted(p.relative_to(other) for p in other.rglob("*" + suffix))
        if not files or len(files) != models or actual != files:
            raise ValueError(f"missing or inconsistent {suffix} files")
        for name in files:
            a, b = reference / name, other / name
            if suffix == metrics:
                # All printed rows, including the mean for test predictions.
                x, y = a.read_bytes().splitlines(), b.read_bytes().splitlines()
                changed = sum(u != v for u, v in zip_longest(x, y))
                result = dict(changed_lines=changed, passed=bool(x) and not changed)
            else:
                result = compare_matrix(a, b, users, widths[suffix])
                result["passed"] = result["max_abs_error"] <= atol and not result.get("changed_ranks")
            checks[str(name)] = result
    return checks


def run(args, workload, binary, folder):
    validation = workload == "validation"
    modes = MODES[args.cache]
    cache = args.cache_dir or folder / "cache"
    metadata = "mselect.tsv" if validation else "learn.tsv"

    def launch(mode, label, destination):
        command = [binary, f"-input_dir={args.input_dir}", f"-output_dir={destination}",
                   f"-usr_threads={args.threads}", f"-max_walk={WORKLOADS[workload]}"]
        if not validation:
            command.append(f"-strategy={workload}")
        if mode == "reference":
            command.append("-reference")
        if mode == "cached":
            command.append(f"-cache_dir={cache}")
        if label == "check" and args.check_scores:
            command.append("-save_vals")
        start = time.perf_counter()
        proc = subprocess.run(command, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if args.log_dir:
            log = args.log_dir / f"{workload}-{mode}-{label}.log"
            log.write_text(proc.stdout + proc.stderr)
        if proc.returncode:
            raise ValueError(f"{workload} {mode} failed: {proc.stderr.strip()}")
        if mode == "cached" and label != "prime":
            hits = sum(line.startswith("Candidate cache hit: ") for line in proc.stderr.splitlines())
            if hits != (1 if validation else 2):
                raise ValueError(f"{workload}: expected cache hits, got {proc.stderr.strip()!r}")
        load = re.search(r"Input time: ([0-9.]+) sec", proc.stdout)
        compute = re.search(r"with (\d+) worker\(s\) in ([0-9.]+) sec", proc.stdout)
        if not (load and compute):
            raise ValueError(f"missing CLI timings, rebuild {binary}")
        return dict(mode=mode, input_s=float(load[1]), compute_s=float(compute[2]), wall_s=wall)

    def warmup(mode):
        launch(mode, "check", folder / mode)
        path = folder / mode / metadata
        meta = dict(line.split("\t", 1) for line in path.read_text().splitlines()[1:])
        expected = "reference" if mode == "reference" else "batch"
        if meta.pop("kernels", None) != expected or ("cache_dir" in meta) != (mode == "cached"):
            raise ValueError(f"incorrect kernel or cache metadata for {mode}")
        meta.pop("cache_dir", None)
        if not validation:
            projection = "baseline" if mode == "reference" else "auto"
            backends = ("portable",) if mode == "reference" else ("neon", "sse2", "portable")
            if (meta.pop("projection", None) != projection
                    or meta.pop("projection_backend", None) not in backends
                    or meta.get("diagnostics") != "0"):
                raise ValueError(f"incorrect fitting metadata for {mode}")
        return meta

    # Each mode gets an untimed correctness pass on the same inputs. Prime
    # separately so the cached check exercises the reader, not the builder.
    print(f"Checking {workload} (K={WORKLOADS[workload]})", flush=True)
    if "cached" in modes:
        launch("cached", "prime", folder / "prime")
    meta = warmup("reference")
    checks = {}
    for mode in modes[1:]:
        if warmup(mode) != meta:
            raise ValueError(f"{mode} and reference configuration differ")
        checks[mode] = compare(folder / "reference", folder / mode, meta, validation,
                               args.check_scores, args.atol)
        for name, check in checks[mode].items():
            if not check["passed"] or check.get("changed_rows"):
                print(f"  {mode} {name} {check}", flush=True)
        passed = sum(c["passed"] for c in checks[mode].values())
        print(f"  {mode} passed {passed}/{len(checks[mode])} file checks", flush=True)

    samples = []
    for i in range(args.reps):
        for mode in reversed(modes) if i % 2 else modes:
            samples.append(launch(mode, str(i + 1), folder / "timed" / mode))
    medians = {}
    if samples:
        print("  mode          input_s   compute_s     wall_s")
        for mode in modes:
            t = {key: statistics.median(s[key] for s in samples if s["mode"] == mode)
                 for key in ("input_s", "compute_s", "wall_s")}
            medians[mode] = t
            print(f"  {mode:10} {t['input_s']:10.6f} {t['compute_s']:11.6f} {t['wall_s']:10.6f}")
    return dict(users=int(meta["users"]), items=int(meta["items"]), workers=int(meta["workers"]),
                validation_candidates=int(meta["validation_candidates"]),
                test_candidates=None if validation else int(meta["test_candidates"]),
                k=int(meta["max_walk"]), checks=checks, samples=samples, medians=medians)


def main():
    args = arguments()
    os.environ.update(BLAS_ENV)
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=BLAS_ENV,
                  python=platform.python_version(), manifest_sha256=check_inputs(args.input_dir),
                  binary_sha256={}, requested_workers=args.threads, reps=args.reps, cache=args.cache,
                  check_scores=args.check_scores, atol=args.atol, workloads={})
    for name in WORKLOADS if args.workload == "all" else [args.workload]:
        program = "perdif_mselect" if name == "validation" else "perdif_learn"
        binary = (args.bin_dir / program).resolve()
        report["binary_sha256"][program] = digest(binary)
        with tempfile.TemporaryDirectory() as tmp:
            report["workloads"][name] = run(args, name, binary, Path(tmp))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not all(check["passed"] for work in report["workloads"].values()
               for files in work["checks"].values() for check in files.values()):
        raise SystemExit("Reference comparison failed. Inspect the differences above.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
