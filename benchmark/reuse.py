"""Compare fresh test walks with reuse on the same warm-cache dictionary fits."""
import argparse
import json
import os
import platform
import statistics
import tempfile
from itertools import permutations, zip_longest
from pathlib import Path

import systems
import yahoo

MODES = ("fresh", "reuse")
# CLI predictions have ten decimal places. Allow one last-place difference
# plus binary conversion error. Fit weights and ranks must agree exactly.
SCORE_ATOL = 1e-10 + 2**-52


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 10],
                   help="requested compute worker counts (default 1 4 10)")
    p.add_argument("--max-walk", type=int, default=3)
    p.add_argument("--solver", choices=("projected", "hull"), default="hull")
    p.add_argument("--pairwise", action="store_true")
    p.add_argument("--tiles", type=int, metavar="N",
                   help="also compare cross-batch reuse with up to N item walks per tile")
    p.add_argument("--reps", type=int, default=6,
                   help="trials per mode and worker count, zero for checks only. Use multiples "
                        "of six with --tiles to balance all launch orders (default 6)")
    p.add_argument("--json", type=Path, help="write checks, profiles, samples and medians")
    args = p.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        p.error("need distinct positive worker counts")
    if args.max_walk < 1 or args.reps < 0:
        p.error("need a positive walk length and nonnegative repetitions")
    if args.tiles is not None and args.tiles < 1:
        p.error("--tiles requires a positive item count")
    return args


def check_scores(reference, dest, meta):
    checks = yahoo.compare(reference, dest, meta, validation=False, scores=True, atol=0.0)
    for name, check in checks.items():
        if name.endswith(".pred"):
            check["passed"] = check["max_abs_error"] <= SCORE_ATOL and not check["changed_ranks"]
        if not check["passed"]:
            raise ValueError(f"{name} differs from fresh scoring: {check}")
    return checks


def expected_walks(data, meta):
    """Independently count distinct eligible seeds in the text files before timing."""
    with (data / "CV.csr").open() as cv:
        targets = list(map(int, cv.readline().split()[1::2]))
    if len(targets) != int(meta["users"]):
        raise ValueError("validation target count differs from user count")
    seeds, history = set(), 0
    with (data / "R.csr").open() as train, (data / "R_full.csr").open() as test:
        for target, before, after in zip_longest(targets, train, test):
            if None in (target, before, after):
                raise ValueError("history row count differs from user count")
            original = set(map(int, before.split()[::2]))
            updated = set(map(int, after.split()[::2]))
            if updated == original | {target}:
                seeds.add(target)
            else:
                history += 1
    models = sum(k.startswith("model_") for k in meta)
    return models * len(seeds), models * history


def speedup(medians, reference, mode):
    ratios = {}
    if medians:
        for key in ("compute_s", "wall_s"):
            t = medians[mode][key]
            ratios[key] = medians[reference][key] / t if t else None
    return ratios


def run(args, binary, folder):
    cache, prime, reference = folder / "cache", folder / "prime", folder / "reference"
    modes = (*MODES, "tiled") if args.tiles else MODES
    orders = list(permutations(modes))

    def launch(threads, mode, dest, *, cold=False, profile=False):
        return systems.launch(binary, args.input_dir, cache, dest, threads, "input-4",
                              solver=args.solver, max_walk=args.max_walk, pairwise=args.pairwise,
                              reuse=mode == "reuse", tiles=args.tiles if mode == "tiled" else None,
                              cold=cold, profile=profile, scores=profile)

    first = args.threads[0]
    config, _, metrics, cold = launch(first, "fresh", prime, cold=True)
    if args.tiles:
        walks, history = expected_walks(args.input_dir, config)
    scaling = {}
    for threads in args.threads:
        print(f"Checking {threads} requested worker(s)", flush=True)
        profiles, checks, samples, medians, workers = {}, {}, [], {}, {}
        # Compare every profile, including alternate worker counts, to the
        # same warm fresh run. Keep prediction I/O out of all timed trials.
        for mode in modes:
            baseline = threads == first and mode == "fresh"
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                dest = reference if baseline else Path(tmp)
                meta, workers[mode], means, profiles[mode] = launch(threads, mode, dest, profile=True)
                if meta != config or means != metrics:
                    raise ValueError(f"configuration or metrics changed for {mode}")
                if baseline:
                    cold["checks"] = systems.compare(reference, prime, config, scores=False)
                else:
                    checks[mode] = check_scores(reference, dest, config)
        counts = profiles["reuse"].pop("reuse")
        if threads != first and counts != scaling[str(first)]["counts"]:
            raise ValueError("reuse counts changed with worker count")
        print(f"Using {workers['reuse']} worker(s), reuse counts {counts}", flush=True)
        if args.tiles:
            tiled = dict(workers=workers["tiled"], counts=profiles["tiled"].pop("reuse"),
                         **profiles["tiled"].pop("tiles"))
            if tiled["walks"] != walks or tiled["counts"]["history"] != history:
                raise ValueError("tile walks or history fallbacks disagree with input histories")
            print(f"Tiled run {tiled}", flush=True)
        for trial in range(args.reps):
            for mode in orders[trial % len(orders)]:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    meta, actual, means, times = launch(threads, mode, Path(tmp))
                    if meta != config or actual != workers[mode] or means != metrics:
                        raise ValueError(f"configuration or metrics changed for {mode} trial "
                                         f"{trial + 1}")
                    systems.compare(reference, Path(tmp), config, scores=False)
                    samples.append(dict(trial=trial + 1, mode=mode, **times))
        if samples:
            print("mode           input_s   compute_s      wall_s")
            for mode in modes:
                m = medians[mode] = {
                    k: statistics.median(s[k] for s in samples if s["mode"] == mode)
                    for k in systems.TIMERS
                }
                print(f"{mode:12} {m['input_s']:9.6f} {m['compute_s']:11.6f} {m['wall_s']:11.6f}")
        result = dict(workers=workers["fresh"], profiles=profiles, counts=counts,
                      checks=checks, samples=samples, medians=medians,
                      speedup=speedup(medians, "fresh", "reuse"))
        if args.tiles:
            tiled["speedup"] = {m: speedup(medians, m, "tiled") for m in MODES} if samples else {}
            result["tiled"] = tiled
        scaling[str(threads)] = result
    return dict(metadata=config, metrics=metrics, cold=cold, scaling=scaling, score_atol=SCORE_ATOL,
                input_threads=systems.INPUT_THREADS["input-4"], cache_sha256=systems.cache_digests(cache))


def main():
    args = arguments()
    os.environ.update(yahoo.BLAS_ENV)
    binary = (args.bin_dir / "perdif_learn").resolve()
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=yahoo.BLAS_ENV,
                  python=platform.python_version(), requested_workers=args.threads, reps=args.reps,
                  manifest_sha256=yahoo.check_inputs(args.input_dir), binary_sha256=yahoo.digest(binary))
    if args.tiles:
        report["reuse_tiles"] = args.tiles
    with tempfile.TemporaryDirectory() as tmp:
        report.update(run(args, binary, Path(tmp)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
