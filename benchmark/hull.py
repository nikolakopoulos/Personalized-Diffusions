"""Benchmark the production projected-gradient and hull solvers with a warm cache."""
import argparse
import csv
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import projection
import yahoo

SOLVERS = ("projected", "hull")
TOL = 1e-12


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--strategy", choices=("dictionary", "ppr", "hk"), default="dictionary")
    p.add_argument("--max-walk", type=int, default=3)
    p.add_argument("--pairwise", action="store_true")
    p.add_argument("--threads", type=int, default=1, help="requested CLI workers")
    p.add_argument("--reps", type=int, default=4, help="timed pairs, zero for checks only")
    p.add_argument("--json", type=Path, help="write checks, raw timings and medians")
    args = p.parse_args()
    if args.threads < 1 or args.max_walk < 1 or args.reps < 0:
        p.error("need positive threads and walk length, and nonnegative repetitions")
    return args


def inspect(folder, solver, meta):
    """Read model/user pairs in a fixed order. Only accepted hull fits promise a small gap."""
    users = int(meta["users"])
    metrics, reasons, objectives, gaps = {}, Counter(), [], []
    vertices = transfers = fallbacks = iterations = 0
    feasibility = 0.0
    for path in sorted((folder / "model_parameters").glob("*.theta")):
        results = folder / "predictions" / path.with_suffix(".results").name
        label, *means = results.read_text().splitlines()[-1].split()
        values = list(map(float, means))
        if label != "MEAN:" or len(values) != 3 or not all(0 <= v <= 1 for v in values):
            raise ValueError(f"invalid metrics in {results.name}")
        metrics[path.stem] = dict(zip(("hr", "arhr", "ndcg"), values))
        with path.with_suffix(".diagnostics.tsv").open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields = ["user", "iterations", "projections_reused", "reason", *projection.FIELDS]
            if solver == "hull":
                fields.extend(("solver", "transfers"))
            if reader.fieldnames != fields:
                raise ValueError(f"unexpected diagnostics header in {f.name}")
            start = len(objectives)
            for u, row in enumerate(reader):
                if None in row or None in row.values() or row["user"] != str(u):
                    raise ValueError(f"invalid diagnostic row {u} in {f.name}")
                change, objective, gap, violation = (float(row[k]) for k in projection.FIELDS)
                steps, reused = int(row["iterations"]), int(row["projections_reused"])
                used, reason = row.get("solver", "projected"), row["reason"]
                moves = int(row.get("transfers", 0))
                if (not all(math.isfinite(v) and v >= 0 for v in (change, objective, gap, violation))
                        or violation > TOL or not 0 <= reused <= steps or moves < 0):
                    raise ValueError(f"invalid diagnostics for user {u} in {f.name}")
                if used == "hull":
                    if (reason not in ("gap", "zero-curvature") or steps != moves or reused
                            or gap > TOL):
                        raise ValueError(f"invalid hull certificate for user {u} in {f.name}")
                    vertices += reason == "gap" and not moves
                elif used == "projected" and reason in ("tolerance", "limit", "zero-curvature"):
                    fallbacks += solver == "hull"
                else:
                    raise ValueError(f"invalid solver or reason for user {u} in {f.name}")
                reasons[reason] += 1
                transfers += moves
                iterations += steps
                objectives.append(objective)
                gaps.append(gap)
                feasibility = max(feasibility, violation)
            if len(objectives) - start != users:
                raise ValueError(f"expected {users} users in {f.name}")
    if not objectives or len(metrics) != sum(k.startswith("model_") for k in meta):
        raise ValueError(f"missing fits for {solver}")
    return objectives, dict(metrics=metrics, fits=len(objectives), reasons=reasons,
                            mean_objective=statistics.mean(objectives), max_gap=max(gaps),
                            max_feasibility=feasibility, iterations=iterations, vertices=vertices,
                            transfers=transfers, fallbacks=fallbacks)


def run(args, binary, folder):
    def launch(solver, destination, diagnose=False, prime=False):
        cmd = [binary, f"-input_dir={args.input_dir}", f"-output_dir={destination}",
               f"-cache_dir={folder / 'cache'}", f"-usr_threads={args.threads}",
               f"-strategy={args.strategy}", f"-max_walk={args.max_walk}", f"-solver={solver}"]
        if args.pairwise:
            cmd.append("-bpr_fit")
        if diagnose:
            cmd.append("-diagnostics")
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if proc.returncode:
            raise ValueError(f"{solver} failed: {proc.stderr.strip()}")
        if prime:
            return
        if sum(s.startswith("Candidate cache hit: ") for s in proc.stderr.splitlines()) != 2:
            raise ValueError(f"{solver}: expected two candidate cache hits")
        load = re.search(r"Input time: ([0-9.]+) sec", proc.stdout)
        compute = re.search(r"with (\d+) worker\(s\) in ([0-9.]+) sec", proc.stdout)
        if not (load and compute):
            raise ValueError(f"missing CLI timings from {binary}")
        lines = (destination / "learn.tsv").read_text().splitlines()
        meta = dict(line.split("\t", 1) for line in lines[1:])
        expected = dict(kernels="batch", projection="auto", solver=solver, workers=compute[1],
                        diagnostics=str(int(diagnose)), strategy=args.strategy,
                        max_walk=str(args.max_walk), loss="pairwise" if args.pairwise else "rmse",
                        save_vals="0")
        if not expected.items() <= meta.items():
            raise ValueError(f"incorrect CLI configuration for {solver}")
        for key in ("cache_dir", "input_dir", "test_file", "diagnostics", "solver"):
            meta.pop(key, None)
        return meta, dict(solver=solver, input_s=float(load[1]), compute_s=float(compute[2]),
                          wall_s=wall)

    launch("hull", folder / "prime", prime=True)
    results, losses = {}, {}
    for solver in SOLVERS:
        meta, _ = launch(solver, folder / solver, diagnose=True)
        if solver == "projected":
            config = meta
        elif meta != config:
            raise ValueError("solver configurations differ")
        losses[solver], results[solver] = inspect(folder / solver, solver, meta)
    if results["projected"]["metrics"].keys() != results["hull"]["metrics"].keys():
        raise ValueError("different models in diagnostic runs")
    delta = [h - p for p, h in zip(losses["projected"], losses["hull"])]
    print(f"Hull: {len(delta)} fits, {results['hull']['vertices']} initial vertices, "
          f"{results['hull']['fallbacks']} fallbacks, mean loss change {statistics.mean(delta):.6g}",
          flush=True)

    # Each timed pass must reproduce its own diagnostic run. Different solvers
    # can legitimately choose different weights, even at the same objective.
    samples, medians, speedup = [], {}, {}
    for trial in range(args.reps):
        for solver in reversed(SOLVERS) if trial % 2 else SOLVERS:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                meta, sample = launch(solver, Path(tmp))
                checks = yahoo.compare(folder / solver, Path(tmp), meta, validation=False,
                                       scores=False, atol=0.0)
                if meta != config or not all(c["passed"] for c in checks.values()):
                    raise ValueError(f"{solver}: trial {trial + 1} differs from its diagnostic run")
                samples.append(dict(trial=trial + 1, **sample))
    if samples:
        print("solver       input_s   compute_s      wall_s")
        for solver in SOLVERS:
            m = medians[solver] = {
                k: statistics.median(s[k] for s in samples if s["solver"] == solver)
                for k in ("input_s", "compute_s", "wall_s")
            }
            print(f"{solver:10} {m['input_s']:9.6f} {m['compute_s']:11.6f} {m['wall_s']:11.6f}")
        for k in ("compute_s", "wall_s"):
            t = medians["hull"][k]
            speedup[k] = medians["projected"][k] / t if t else None
    return dict(metadata=config, workers=int(config["workers"]), results=results,
                mean_loss_delta=statistics.mean(delta), max_loss_increase=max(0.0, max(delta)),
                samples=samples, medians=medians, speedup=speedup)


def main():
    args = arguments()
    os.environ.update(yahoo.BLAS_ENV)
    binary = (args.bin_dir / "perdif_learn").resolve()
    report = dict(platform=platform.platform(), machine=platform.machine(), blas_env=yahoo.BLAS_ENV,
                  python=platform.python_version(), requested_workers=args.threads, reps=args.reps,
                  manifest_sha256=yahoo.check_inputs(args.input_dir), binary_sha256=yahoo.digest(binary))
    with tempfile.TemporaryDirectory() as tmp:
        report.update(run(args, binary, Path(tmp)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
