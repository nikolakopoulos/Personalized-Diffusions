"""Compare experimental PerDif solvers on the same split and check repeatability."""
import argparse
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path

import yahoo

SOLVERS = ("baseline", "gap", "active", "hull")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--cache-dir", type=Path, help="reuse candidate lists across trials")
    p.add_argument("--strategy", choices=("dictionary", "hk", "ppr"), default="dictionary")
    p.add_argument("--max-walk", type=int, default=3)
    p.add_argument("--pairwise", action="store_true")
    p.add_argument("--gap-tol", type=float, default=1e-8, help="gap tolerance (default 1e-8)")
    p.add_argument("--reps", type=int, default=4, help="timed passes, zero for checks only")
    p.add_argument("--json", type=Path, help="write results, raw timings and medians")
    args = p.parse_args()
    if (not 1 <= args.max_walk <= 29 or args.reps < 0
            or not math.isfinite(args.gap_tol) or args.gap_tol <= 0):
        p.error("need walk length 1..29, nonnegative reps and a positive finite gap tolerance")
    return args


def parse(output):
    results, times = {}, {}
    for line in output.splitlines():
        if not line.startswith("solver="):
            continue
        name, *fields = line.split()
        solver = name.split("=", 1)[1]
        if solver not in SOLVERS or solver in results:
            raise ValueError(f"unexpected or duplicate solver: {solver}")
        results[solver], times[solver] = {}, {}
        for field in fields:
            key, raw = field.split("=", 1)
            timing = key.endswith("_s")
            row = times[solver] if timing else results[solver]
            value = int(raw) if raw.isdigit() else float(raw)
            if not key or key in row or not math.isfinite(value) or (timing and value < 0):
                raise ValueError(f"{solver}: invalid field {field}")
            row[key] = value
        if (not {"fit_s", "score_s", "walk_s", "compute_s"} <= times[solver].keys()
                or not {"users", "changed_ranks", "changed_hits", "fallbacks", "max_gap"} <= results[solver].keys()):
            raise ValueError(f"{solver}: incomplete output")
    if results.keys() != set(SOLVERS):
        raise ValueError("expected one result for each solver")
    return results, times


def main():
    args = arguments()
    binary = (args.bin_dir / "perdif_solvers").resolve()
    command = [binary, f"-input_dir={args.input_dir}", f"-strategy={args.strategy}",
               f"-max_walk={args.max_walk}"]
    if args.pairwise:
        command.append("-bpr_fit")
    if args.cache_dir:
        command.append(f"-cache_dir={args.cache_dir}")
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=yahoo.BLAS_ENV,
                  python=platform.python_version(), manifest_sha256=yahoo.check_inputs(args.input_dir),
                  binary_sha256=yahoo.digest(binary), strategy=args.strategy, max_walk=args.max_walk,
                  pairwise=args.pairwise, gap_tol=args.gap_tol, reps=args.reps,
                  cache=bool(args.cache_dir))
    env = dict(os.environ, **yahoo.BLAS_ENV, PERDIF_GAP_TOL=str(args.gap_tol))

    def launch(offset):
        env["PERDIF_SOLVER_OFFSET"] = str(offset)
        proc = subprocess.run(command, env=env, capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(f"perdif_solvers failed: {proc.stderr.strip()}")
        return parse(proc.stdout)

    reference, warmup = launch(0)
    samples, medians = [], {}
    for trial in range(1, args.reps + 1):
        offset = (trial - 1) % len(SOLVERS)
        results, times = launch(offset)
        for solver in SOLVERS:
            if results[solver] != reference[solver] or times[solver].keys() != warmup[solver].keys():
                raise ValueError(f"{solver}: trial {trial} differs from warm-up")
        samples.append(dict(trial=trial, offset=offset, timings=times))

    print("solver        fit_s   fit_gain  compute_s  compute_gain   changed_ranks  changed_hits  fallbacks")
    for solver in SOLVERS:
        fit = speed = compute = total_speed = "-"
        if samples:
            t = medians[solver] = {
                key: statistics.median(s["timings"][solver][key] for s in samples)
                for key in warmup[solver]
            }
            fit = f"{t['fit_s']:.6f}"
            t["speedup"] = medians["baseline"]["fit_s"] / t["fit_s"] if t["fit_s"] else None
            compute = f"{t['compute_s']:.6f}"
            t["compute_speedup"] = (medians["baseline"]["compute_s"] / t["compute_s"]
                                    if t["compute_s"] else None)
            if t["compute_speedup"] is not None:
                total_speed = f"{t['compute_speedup']:.2f}x"
            if t["speedup"] is not None:
                speed = f"{t['speedup']:.2f}x"
        r = reference[solver]
        print(f"{solver:8} {fit:>10} {speed:>10} {compute:>10} {total_speed:>13}"
              f" {r['changed_ranks']:15} {r['changed_hits']:13} {r['fallbacks']:10}")
    if args.json:
        report.update(results=reference, samples=samples, medians=medians)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
