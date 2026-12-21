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
INPUT_THREADS = {"input-1": 1, "input-2": 2, "input-4": 4}
PHASES = ("model", "history", "candidates", "fit", "score", "evaluate")
LOADING_PHASES = PHASES + ("source", "payload", "validation")
TIMERS = ("input_s", "compute_s", "wall_s")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 10],
                   help="requested compute worker counts, in order (default 1 4 10)")
    p.add_argument("--candidate-loading", action="store_true",
                   help="compare 1, 2 and 4 input threads with all inputs cached and automatic "
                        "traversal at each compute worker count")
    p.add_argument("--reps", type=int, default=4,
                   help="trials per mode (default 4), zero for checks only. Use multiples of "
                        "3 for balanced --candidate-loading trials or 4 otherwise")
    p.add_argument("--json", type=Path, help="write checks, profiles, samples and medians")
    args = p.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads) or args.reps < 0:
        p.error("need distinct positive worker counts and nonnegative repetitions")
    return args


def read_profile(output, loaders=None):
    lines = [line for line in output.splitlines() if line.startswith("Profile ")]
    if len(lines) != 1:
        raise ValueError("expected one CLI profile")
    fields = dict(field.split("=", 1) for field in lines[0].split()[1:])
    names = LOADING_PHASES if loaders else PHASES
    if not fields.keys() >= set(names):
        raise ValueError("incomplete CLI profile")
    phases = {k: float(fields[k]) for k in names}
    if not all(math.isfinite(t) and t >= 0 for t in phases.values()):
        raise ValueError("invalid CLI profile")
    if loaders:
        splits = min(loaders, 2)
        # These profiles always use a warm cache for both candidate files.
        for key, expected in (("split_workers", splits), ("checksum_workers", loaders - splits)):
            if fields.get(key) != str(expected):
                raise ValueError(f"expected {key}={expected}, saw {fields.get(key)}")
            phases[key] = expected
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


def read_tiles(output, limit, meta):
    lines = re.findall(r"^Tiles count=(\d+) walks=(\d+) peak_bytes=(\d+)$", output, re.M)
    if len(lines) != 1:
        raise ValueError("expected one tile profile")
    count, walks, peak = map(int, lines[0])
    # Step zero is implicit. Each stored walk occupies K catalog-sized vectors.
    width, remainder = divmod(peak, 8 * int(meta["items"]) * int(meta["max_walk"]))
    if remainder or width > min(limit, walks) or not count <= walks <= count * width:
        raise ValueError("inconsistent tile counts or memory use")
    return dict(count=count, walks=walks, peak_bytes=peak)


def launch(binary, data, cache, dest, threads, mode, *, cold=False, profile=False, scores=False,
           solver="hull", max_walk=3, pairwise=False, reuse=False, tiles=None,
           batch_width=None, push_kernel=None, pull_kernel=None):
    loaders = INPUT_THREADS.get(mode)
    inputs = mode != "candidates"
    traversal = "auto" if loaders else mode
    if not inputs:
        traversal = "push"
    cmd = [binary, f"-input_dir={data}", f"-output_dir={dest}", f"-cache_dir={cache}",
           f"-usr_threads={threads}", "-strategy=dictionary", f"-max_walk={max_walk}", f"-solver={solver}",
           f"-traversal={traversal}"]
    for key, value in (("batch_width", batch_width), ("push_kernel", push_kernel),
                       ("pull_kernel", pull_kernel)):
        if value is not None:
            cmd.append(f"-{key}={value}")
    if pairwise:
        cmd.append("-bpr_fit")
    if tiles is not None:
        cmd.append(f"-reuse_tiles={tiles}")
    elif reuse:
        cmd.append("-reuse_walks")
    if inputs:
        cmd.append("-cache_inputs")
    if loaders:
        cmd.append(f"-input_threads={loaders}")
    if profile:
        cmd.append("-profile")
    if scores:
        cmd.append("-save_vals")
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if proc.returncode or (loaders and "Cannot start input thread" in proc.stderr):
        raise ValueError(f"{mode} failed: {proc.stderr.strip()}")
    load = re.search(r"Input time: ([0-9.]+) sec", proc.stdout)
    compute = re.search(r"with (\d+) worker\(s\) in ([0-9.]+) sec", proc.stdout)
    if not (load and compute):
        raise ValueError(f"missing CLI timings from {binary}")
    lines = (dest / "learn.tsv").read_text().splitlines()
    meta = dict(line.split("\t", 1) for line in lines[1:])
    # Tile scheduling can use fewer workers when few targets need diffusion.
    limit = min(threads, 1024, (int(meta["users"]) + 7) // 8)
    workers = int(compute[1])
    if not 1 <= workers <= limit or (tiles is None and workers != limit):
        raise ValueError(f"unexpected worker count {workers} for a budget of {limit}")
    expected = dict(kernels="batch", strategy="dictionary", solver=solver,
                    loss="pairwise" if pairwise else "rmse",
                    max_walk=str(max_walk), workers=compute[1], traversal=traversal,
                    diagnostics="0", save_vals=str(int(scores)))
    if (meta.pop("reuse_walks", "0") != str(int(reuse or tiles is not None))
            or meta.pop("reuse_tiles", None) != (str(tiles) if tiles is not None else None)):
        raise ValueError("incorrect walk reuse mode")
    if loaders:
        expected["input_threads"] = str(loaders)
    if not expected.items() <= meta.items() or meta.get("cache_inputs", "0") != str(int(inputs)):
        raise ValueError(f"incorrect CLI configuration for {mode}")
    models = sum(k.startswith("model_") for k in meta)
    check_cache(proc.stderr, models, inputs, cold)
    metrics = read_metrics(proc.stdout, models)
    for key in ("input_dir", "cache_dir", "test_file", "workers", "save_vals", "profile",
                "input_threads"):
        meta.pop(key, None)
    if not loaders:
        meta.pop("traversal")
        meta.pop("cache_inputs", None)
    if profile:
        times = read_profile(proc.stdout, loaders)
        if reuse or tiles is not None:
            lines = re.findall(r"^Reuse applied=(\d+) history=(\d+) tie=(\d+)$", proc.stdout, re.M)
            if len(lines) != 1 or times["score"] != 0:
                raise ValueError("expected one fused fit and score profile with reuse counters")
            counts = dict(zip(("applied", "history", "tie"), map(int, lines[0])))
            if sum(counts.values()) != models * int(meta["users"]):
                raise ValueError("inconsistent walk reuse counts")
            times["reuse"] = counts
        if tiles is not None:
            times["tiles"] = read_tiles(proc.stdout, tiles, meta)
    else:
        times = dict(input_s=float(load[1]), compute_s=float(compute[2]), wall_s=wall)
    return meta, workers, metrics, times


def compare(reference, dest, meta, scores):
    checks = yahoo.compare(reference, dest, meta, validation=False, scores=scores, atol=0.0)
    if not all(c["passed"] for c in checks.values()):
        raise ValueError(f"outputs differ from the baseline: {checks}")
    return checks


def cache_digests(cache):
    return {str(p.relative_to(cache)): yahoo.digest(p) for p in cache.rglob("*") if p.is_file()}


def run(args, binary, folder):
    modes = tuple(INPUT_THREADS) if args.candidate_loading else MODES
    cache, reference = folder / "cache", folder / "reference"
    first = args.threads[0]
    prime = modes[0] if args.candidate_loading else "push"
    config, workers, metrics, times = launch(binary, args.input_dir, cache, folder / prime,
                                             first, prime, cold=True)
    cold = {prime: dict(requested_workers=first, workers=workers, **times)}
    cache_bytes = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file())
    if args.candidate_loading:
        # Check each parallel build against the serial cache. All warm
        # launches read the serial files, independent of the chosen mode.
        hashes = cache_digests(cache)
        for mode in modes[1:]:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                meta, actual, means, times = launch(binary, args.input_dir, Path(tmp),
                                                     folder / mode, first, mode, cold=True)
                if (meta != config or actual != workers or means != metrics or
                        cache_digests(Path(tmp)) != hashes):
                    raise ValueError(f"cold run or cache contents changed for {mode}")
                cold[mode] = dict(requested_workers=first, workers=actual, **times)
    scaling = {}
    for threads in args.threads:
        profiles, checks, samples, medians = {}, {}, [], {}
        print(f"Checking {threads} requested worker(s)", flush=True)
        for mode in modes:
            baseline = threads == first and mode == modes[0]
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                dest = reference if baseline else Path(tmp)
                meta, actual, means, profiles[mode] = launch(
                    binary, args.input_dir, cache, dest, threads, mode, profile=True,
                    scores=threads == first)
                if mode == modes[0] and threads != first:
                    workers = actual
                if meta != config or actual != workers or means != metrics:
                    raise ValueError(f"configuration or metrics changed for {mode}")
                if baseline:
                    for name, result in cold.items():
                        result["checks"] = compare(reference, folder / name, config, scores=False)
                else:
                    checks[mode] = compare(reference, dest, config, scores=threads == first)

        for trial in range(args.reps):
            offset = trial % len(modes)
            for mode in modes[offset:] + modes[:offset]:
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
            for mode in modes:
                m = medians[mode] = {
                    k: statistics.median(s[k] for s in samples if s["mode"] == mode)
                    for k in TIMERS
                }
                print(f"{mode:12} {m['input_s']:9.6f} {m['compute_s']:11.6f} {m['wall_s']:11.6f}")
        scaling[str(threads)] = dict(workers=workers, profiles=profiles, checks=checks,
                                     samples=samples, medians=medians)
    report = dict(metadata=config, metrics=metrics, cache_bytes=cache_bytes, scaling=scaling)
    if args.candidate_loading:
        report.update(input_threads=INPUT_THREADS, cache_sha256=hashes, cold=cold)
    else:
        report["cold"] = cold["push"]
    return report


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
