"""Measure PerDif input caching, traversal and worker scaling on the same fits."""
import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import yahoo

MODES = ("candidates", "push", "auto", "pull")
PHASES = ("model", "history", "candidates", "fit", "score", "evaluate")
TIMERS = ("input_s", "compute_s", "wall_s")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 10],
                   help="requested worker counts, in order (default 1 4 10)")
    p.add_argument("--reps", type=int, default=4, help="trials per mode, zero for checks only")
    p.add_argument("--json", type=Path, help="write checks, profiles, samples and medians")
    args = p.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads) or args.reps < 0:
        p.error("need distinct positive worker counts and nonnegative repetitions")
    return args


def read_profile(output):
    lines = [line for line in output.splitlines() if line.startswith("Profile ")]
    if len(lines) != 1:
        raise ValueError("expected one CLI profile")
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    if not fields.keys() >= set(PHASES):
        raise ValueError("incomplete CLI profile")
    phases = {k: float(fields[k]) for k in PHASES}
    if not all(math.isfinite(t) and t >= 0 for t in phases.values()):
        raise ValueError("invalid CLI profile")
    return phases


def read_metrics(output, models):
    lines = re.findall(r"^RESULTS : (.*): HR=(\S+)  ARHR=(\S+)  NDCG=(\S+)$", output, re.M)
    metrics = {model: dict(hr=float(hr), arhr=float(arhr), ndcg=float(ndcg))
               for model, hr, arhr, ndcg in lines}
    if (not models or len(lines) != models or len(metrics) != models
            or not all(0 <= v <= 1 for row in metrics.values() for v in row.values())):
        raise ValueError("missing or invalid CLI metrics")
    return metrics


def check_cache(log, models, inputs, cold):
    for name, count in (("Candidate", 2), ("History", 2 if inputs else 0),
                        ("Model", models if inputs else 0)):
        messages = [line for line in log.splitlines() if line.startswith(f"{name} cache ")]
        action = "wrote" if cold else "hit"
        if len(messages) != count or any(not line.startswith(f"{name} cache {action}: ")
                                         for line in messages):
            raise ValueError(f"expected {count} {name} cache '{action}' messages, got {messages}")


def launch(binary, data, cache, dest, threads, mode, *, cold=False, profile=False, scores=False):
    inputs = mode != "candidates"
    traversal = mode if inputs else "push"
    cmd = [binary, f"-input_dir={data}", f"-output_dir={dest}", f"-cache_dir={cache}",
           f"-usr_threads={threads}", "-strategy=dictionary", "-max_walk=3", "-solver=hull",
           f"-traversal={traversal}"]
    if inputs:
        cmd.append("-cache_inputs")
    if profile:
        cmd.append("-profile")
    if scores:
        cmd.append("-save_vals")
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if proc.returncode:
        raise ValueError(f"{mode} failed: {proc.stderr.strip()}")
    load = re.search(r"Input time: ([0-9.]+) sec", proc.stdout)
    compute = re.search(r"with (\d+) worker\(s\) in ([0-9.]+) sec", proc.stdout)
    if not (load and compute):
        raise ValueError(f"missing CLI timings from {binary}")
    lines = (dest / "learn.tsv").read_text().splitlines()
    meta = dict(line.split("\t", 1) for line in lines[1:])
    # The CLI assigns groups of eight users, up to 1024 work blocks per model.
    workers = min(threads, 1024, (int(meta["users"]) + 7) // 8)
    if int(compute[1]) != workers:
        raise ValueError(f"expected {workers} workers, saw {compute[1]}")
    expected = dict(kernels="batch", strategy="dictionary", solver="hull", loss="rmse",
                    max_walk="3", workers=compute[1], traversal=traversal,
                    diagnostics="0", save_vals=str(int(scores)))
    if not expected.items() <= meta.items() or meta.get("cache_inputs", "0") != str(int(inputs)):
        raise ValueError(f"incorrect CLI configuration for {mode}")
    models = sum(k.startswith("model_") for k in meta)
    check_cache(proc.stderr, models, inputs, cold)
    metrics = read_metrics(proc.stdout, models)
    for key in ("input_dir", "cache_dir", "test_file", "workers", "traversal", "save_vals",
                "profile", "cache_inputs"):
        meta.pop(key, None)
    times = dict(input_s=float(load[1]), compute_s=float(compute[2]), wall_s=wall)
    return meta, int(compute[1]), metrics, read_profile(proc.stdout) if profile else times


def compare(reference, dest, meta, scores):
    checks = yahoo.compare(reference, dest, meta, validation=False, scores=scores, atol=0.0)
    if not all(c["passed"] for c in checks.values()):
        raise ValueError(f"outputs differ from the candidate-only push run: {checks}")
    return checks


def run(args, binary, folder):
    cache, prime, reference = folder / "cache", folder / "prime", folder / "reference"
    first = args.threads[0]
    config, workers, metrics, cold = launch(binary, args.input_dir, cache, prime, first, "push",
                                             cold=True)
    cold.update(requested_workers=first, workers=workers)
    cache_bytes = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file())
    scaling = {}
    for threads in args.threads:
        profiles, checks, samples, medians = {}, {}, [], {}
        print(f"Checking {threads} requested worker(s)", flush=True)
        for mode in MODES:
            baseline = threads == first and mode == "candidates"
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                dest = reference if baseline else Path(tmp)
                meta, actual, means, profiles[mode] = launch(
                    binary, args.input_dir, cache, dest, threads, mode, profile=True,
                    scores=threads == first)
                if mode == "candidates" and threads != first:
                    workers = actual
                if meta != config or actual != workers or means != metrics:
                    raise ValueError(f"configuration or metrics changed for {mode}")
                if baseline:
                    cold["checks"] = compare(reference, prime, config, scores=False)
                else:
                    checks[mode] = compare(reference, dest, config, scores=threads == first)

        for trial in range(args.reps):
            offset = trial % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    meta, actual, means, times = launch(binary, args.input_dir, cache, Path(tmp),
                                                        threads, mode)
                    if meta != config or actual != workers or means != metrics:
                        raise ValueError(f"configuration or metrics changed for {mode} trial "
                                         f"{trial + 1}")
                    compare(reference, Path(tmp), config, scores=False)
                    samples.append(dict(trial=trial + 1, mode=mode, **times))
        if samples:
            print(f"Using {workers} worker(s)")
            print("mode           input_s   compute_s      wall_s")
            for mode in MODES:
                m = medians[mode] = {
                    k: statistics.median(s[k] for s in samples if s["mode"] == mode)
                    for k in TIMERS
                }
                print(f"{mode:12} {m['input_s']:9.6f} {m['compute_s']:11.6f} {m['wall_s']:11.6f}")
        scaling[str(threads)] = dict(workers=workers, profiles=profiles, checks=checks,
                                     samples=samples, medians=medians)
    return dict(metadata=config, metrics=metrics, cache_bytes=cache_bytes, cold=cold,
                scaling=scaling)


def main():
    args = arguments()
    os.environ.update(yahoo.BLAS_ENV)
    binary = (args.bin_dir / "perdif_learn").resolve()
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=yahoo.BLAS_ENV,
                  python=platform.python_version(), requested_workers=args.threads, reps=args.reps,
                  manifest_sha256=yahoo.check_inputs(args.input_dir),
                  binary_sha256=yahoo.digest(binary))
    with tempfile.TemporaryDirectory() as tmp:
        report.update(run(args, binary, Path(tmp)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
