"""Compare two PerDif builds on identical warm-cache, tiled dictionary fits."""
import argparse
import json
import os
import platform
import statistics
import tempfile
from pathlib import Path

import reuse
import systems
import yahoo

MODES = ("baseline", "candidate")
OPTIONS = ("batch_width", "push_kernel", "pull_kernel")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-bin-dir", type=Path, required=True,
                   help="directory containing the earlier perdif_learn executable")
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 10],
                   help="requested compute worker counts (default 1 4 10)")
    p.add_argument("--max-walk", type=int, default=3)
    p.add_argument("--tiles", type=int, default=8, help="item walks per tile (default 8)")
    candidate = p.add_argument_group("candidate only", "Leave the baseline's kernel settings unchanged.")
    candidate.add_argument("--batch-width", choices=("auto", "1", "4", "8", "16"))
    candidate.add_argument("--push-kernel", choices=("auto", "portable", "native"))
    candidate.add_argument("--pull-kernel", choices=("auto", "portable", "native"))
    p.add_argument("--reps", type=int, default=6,
                   help="pairs per worker count (default 6), even for balanced order, zero for checks only")
    p.add_argument("--json", type=Path, help="write checks, profiles, samples and medians")
    args = p.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        p.error("need distinct positive worker counts")
    if args.max_walk < 1 or args.tiles < 1 or args.reps < 0:
        p.error("need positive walk length and tile size, and nonnegative repetitions")
    return args


def run(args, binaries, folder):
    cache, prime, reference = folder / "cache", folder / "prime", folder / "reference"
    requested = {k: v for k, v in vars(args).items() if k in OPTIONS and v is not None}
    candidate_options = {}

    def launch(mode, threads, dest, *, cold=False, profile=False):
        flags = requested if mode == "candidate" else {}
        meta, workers, metrics, times = systems.launch(
            binaries[mode], args.input_dir, cache, dest, threads, "input-4",
            solver="hull", max_walk=args.max_walk, tiles=args.tiles,
            cold=cold, profile=profile, scores=profile, **flags)
        # Only the requested controls and the detected ISA may differ. Lock
        # the backend to the first candidate profile across all later runs.
        actual = {k: meta.pop(k) for k in (*OPTIONS, "sparse_backend") if k in meta}
        if flags and not candidate_options:
            backend = actual.get("sparse_backend")
            if backend not in ("portable", "neon", "avx2", "avx512"):
                raise ValueError("missing or unknown sparse backend")
            candidate_options.update(flags, sparse_backend=backend)
        if actual != (candidate_options if flags else {}):
            raise ValueError(f"incorrect sparse kernel options for {mode}: {actual}")
        return meta, workers, metrics, times

    # Both builds read the same cache. Save predictions only for the untimed
    # profiles and check every build and worker count against a single result.
    first = args.threads[0]
    config, initial_workers, metrics, cold = launch("baseline", first, prime, cold=True)
    walks, history = reuse.expected_walks(args.input_dir, config)
    scaling = {}
    for threads in args.threads:
        print(f"Checking {threads} requested worker(s)", flush=True)
        profiles, checks, samples, medians = {}, {}, [], {}
        for mode in MODES:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                initial = mode == "baseline" and threads == first
                dest = reference if initial else Path(tmp)
                meta, actual, means, profile = launch(mode, threads, dest, profile=True)
                if meta != config or means != metrics:
                    raise ValueError(f"configuration or metrics changed for {mode}")
                if mode == "baseline":
                    workers = actual
                    if profile["tiles"]["walks"] != walks or profile["reuse"]["history"] != history:
                        raise ValueError("tile walks or history fallbacks disagree with input histories")
                elif actual != workers or any(profile[k] != profiles["baseline"][k]
                                               for k in ("tiles", "reuse")):
                    raise ValueError("worker count or tiled workload differs between builds")
                profiles[mode] = profile
                if initial:
                    if workers != initial_workers:
                        raise ValueError("worker count changed after cache construction")
                    cold["checks"] = systems.compare(reference, prime, config, scores=False)
                else:
                    checks[mode] = systems.compare(reference, dest, config, scores=True)

        for trial in range(args.reps):
            for mode in MODES if trial % 2 == 0 else reversed(MODES):
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    meta, actual, means, times = launch(mode, threads, Path(tmp))
                    if meta != config or actual != workers or means != metrics:
                        raise ValueError(f"configuration or metrics changed for {mode} trial {trial + 1}")
                    systems.compare(reference, Path(tmp), config, scores=False)
                    samples.append(dict(trial=trial + 1, mode=mode, **times))
        if samples:
            print(f"Using {workers} worker(s)")
            print("mode           input_s   compute_s      wall_s")
            for mode in MODES:
                m = medians[mode] = {
                    k: statistics.median(s[k] for s in samples if s["mode"] == mode)
                    for k in systems.TIMERS
                }
                print(f"{mode:12} {m['input_s']:9.6f} {m['compute_s']:11.6f} {m['wall_s']:11.6f}")
        scaling[str(threads)] = dict(workers=workers, profiles=profiles, checks=checks,
                                     samples=samples, medians=medians,
                                     speedup=reuse.speedup(medians, "baseline", "candidate"))
    report = dict(metadata=config, metrics=metrics, cold=cold, scaling=scaling,
                  input_threads=systems.INPUT_THREADS["input-4"], cache_sha256=systems.cache_digests(cache))
    if candidate_options:
        report["candidate_options"] = candidate_options
    return report


def main():
    args = arguments()
    os.environ.update(yahoo.BLAS_ENV)
    binaries = dict(baseline=(args.baseline_bin_dir / "perdif_learn").resolve(),
                    candidate=(args.bin_dir / "perdif_learn").resolve())
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=yahoo.BLAS_ENV,
                  python=platform.python_version(), requested_workers=args.threads, reps=args.reps,
                  reuse_tiles=args.tiles, manifest_sha256=yahoo.check_inputs(args.input_dir),
                  binary_sha256={mode: yahoo.digest(binary) for mode, binary in binaries.items()})
    with tempfile.TemporaryDirectory() as tmp:
        report.update(run(args, binaries, Path(tmp)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
