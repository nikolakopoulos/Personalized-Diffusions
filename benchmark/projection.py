"""Check and time the baseline, reuse and auto projection policies on one split."""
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

import yahoo

MODES = ("baseline", "reuse", "auto")
FIELDS = ("max_change", "objective", "dual_gap", "feasibility")
REASONS = ("tolerance", "limit", "zero-curvature", "single-best")
ATOL = 1e-12


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=yahoo.ROOT)
    p.add_argument("--input-dir", type=Path, default=yahoo.ROOT / "data/in/yahoo")
    p.add_argument("--strategy", choices=["dictionary", "ppr", "hk", "free", "single-best"],
                   default="dictionary")
    p.add_argument("--max-walk", type=int, default=3)
    p.add_argument("--pairwise", action="store_true", help="use the pairwise loss")
    p.add_argument("--threads", type=int, default=1, help="number of CLI workers")
    p.add_argument("--reps", type=int, default=5, help="passes per policy, zero for checks only")
    p.add_argument("--json", type=Path, help="write metadata, diagnostics, checks and timings")
    args = p.parse_args()
    if args.threads < 1 or args.max_walk < 1 or args.reps < 0:
        p.error("need positive threads and walk length, and nonnegative repetitions")
    return args


def diagnostics(folder, users):
    records = []
    # Match the model and user order used to compare the printed parameters.
    for path in sorted((folder / "model_parameters").glob("*.theta")):
        with path.with_suffix(".diagnostics.tsv").open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if reader.fieldnames != ["user", "iterations", "projections_reused", "reason", *FIELDS]:
                raise ValueError(f"unexpected diagnostics header in {f.name}")
            start = len(records)
            for u, row in enumerate(reader):
                if None in row or None in row.values() or row["user"] != str(u):
                    raise ValueError(f"invalid diagnostic row for user {u} in {f.name}")
                for key in ("iterations", "projections_reused"):
                    row[key] = int(row[key])
                for key in FIELDS:
                    row[key] = float(row[key])
                if (row["reason"] not in REASONS or
                        not 0 <= row["projections_reused"] <= row["iterations"] or
                        not all(math.isfinite(row[k]) for k in FIELDS)):
                    raise ValueError(f"invalid diagnostics for user {u} in {f.name}")
                records.append(row)
            if len(records) - start != users:
                raise ValueError(f"expected {users} users in {f.name}")
    if not records:
        raise ValueError(f"missing model parameters in {folder}")
    return records


def distribution(values):
    x = sorted(values)
    if not x:
        return None
    # Nearest-rank upper percentiles, including when only one fit hits the cap.
    return dict(min=x[0], mean=statistics.mean(x), median=statistics.median(x), max=x[-1],
                **{f"p{p}": x[math.ceil(len(x) * p / 100) - 1] for p in (90, 95, 99)})


def summarize(rows):
    steps = [r["iterations"] for r in rows]
    total = sum(steps)
    reused = sum(r["projections_reused"] for r in rows)
    capped = [r["dual_gap"] for r in rows if r["reason"] == "limit"]
    return dict(fits=len(rows), reasons=Counter(r["reason"] for r in rows), at_limit=len(capped),
                iterations=distribution(steps), total_iterations=total, projections_reused=reused,
                reuse_percent=100 * reused / total if total else 0.0,
                dual_gap=distribution(r["dual_gap"] for r in rows),
                dual_gap_at_limit=distribution(capped),
                max_feasibility=max(r["feasibility"] for r in rows))


def differences(reference, rows, tolerances):
    if len(rows) != len(reference):
        raise ValueError("different numbers of fits")
    pairs = list(zip(reference, rows))
    iterations = sum(a["iterations"] != b["iterations"] for a, b in pairs)
    reasons = sum(a["reason"] != b["reason"] for a, b in pairs)
    errors = {k: max(abs(a[k] - b[k]) for a, b in pairs) for k in FIELDS}
    passed = not iterations and not reasons and all(errors[k] <= tolerances[k] for k in FIELDS)
    return dict(changed_iterations=iterations, changed_reasons=reasons,
                max_abs=errors, passed=passed)


def run(args, binary, folder):
    def launch(mode, destination, diagnose=False, prime=False):
        cmd = [binary, f"-input_dir={args.input_dir}", f"-output_dir={destination}",
               f"-cache_dir={folder / 'cache'}", f"-usr_threads={args.threads}",
               f"-strategy={args.strategy}", f"-max_walk={args.max_walk}", f"-projection={mode}"]
        if args.pairwise:
            cmd.append("-bpr_fit")
        if diagnose:
            cmd.append("-diagnostics")
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if proc.returncode:
            raise ValueError(f"{mode} failed: {proc.stderr.strip()}")
        if prime:
            return
        hits = sum(s.startswith("Candidate cache hit: ") for s in proc.stderr.splitlines())
        if hits != 2:
            raise ValueError(f"{mode}: expected two candidate cache hits, got {hits}")
        load = re.search(r"Input time: ([0-9.]+) sec", proc.stdout)
        compute = re.search(r"with \d+ worker\(s\) in ([0-9.]+) sec", proc.stdout)
        if not (load and compute):
            raise ValueError(f"missing CLI timings from {binary}")
        lines = (destination / "learn.tsv").read_text().splitlines()
        meta = dict(line.split("\t", 1) for line in lines[1:])
        expected = dict(kernels="batch", projection=mode, diagnostics=str(int(diagnose)),
                        strategy=args.strategy, max_walk=str(args.max_walk), save_vals="0",
                        loss="pairwise" if args.pairwise else "rmse")
        backends = ("portable", "neon", "sse2") if mode == "auto" else ("portable",)
        if not expected.items() <= meta.items() or meta.get("projection_backend") not in backends:
            raise ValueError(f"incorrect projection metadata for {mode}")
        for key in ("cache_dir", "input_dir", "test_file", "diagnostics"):
            meta.pop(key, None)
        sample = dict(mode=mode, input_s=float(load[1]), compute_s=float(compute[1]), wall_s=wall)
        return meta, sample

    tolerances = dict.fromkeys(FIELDS, ATOL)
    if args.pairwise:
        tolerances["objective"] = 1e-10
    metadata, summaries, checks = {}, {}, {}
    # Prime once, then exercise the warm cache on every policy before timing.
    launch("baseline", folder / "prime", prime=True)
    for mode in MODES:
        meta, _ = launch(mode, folder / mode, diagnose=True)
        metadata[mode] = meta
        rows = diagnostics(folder / mode, int(meta["users"]))
        stats = summaries[mode] = summarize(rows)
        if mode == "baseline":
            if stats["projections_reused"]:
                raise ValueError("baseline reported reused projections")
            reference = rows
        else:
            files = yahoo.compare(folder / "baseline", folder / mode, meta,
                                  validation=False, scores=False, atol=ATOL)
            delta = differences(reference, rows, tolerances)
            passed = delta["passed"] and all(f["passed"] for f in files.values())
            checks[mode] = dict(artifacts=files, diagnostics=delta, passed=passed)
            if not passed:
                print(f"  {mode} differences: {checks[mode]}", flush=True)
        print(f"{mode:8} {meta['projection_backend']:9} fits={stats['fits']} "
              f"iterations={stats['total_iterations']} median={stats['iterations']['median']} "
              f"p95={stats['iterations']['p95']} limit={stats['at_limit']} "
              f"reuse={stats['reuse_percent']:.3f}% max_gap={stats['dual_gap']['max']:.6g}",
              flush=True)

    samples, medians = [], {}
    # Every three repetitions put each policy in each position once.
    for trial in range(args.reps):
        shift = trial % len(MODES)
        for mode in MODES[shift:] + MODES[:shift]:
            meta, sample = launch(mode, folder / "timed" / mode)
            if meta != metadata[mode]:
                raise ValueError(f"{mode}: timed and diagnostic configurations differ")
            samples.append(dict(trial=trial + 1, **sample))
    if samples:
        print("mode        input_s   compute_s      wall_s")
        for mode in MODES:
            t = {k: statistics.median(s[k] for s in samples if s["mode"] == mode)
                 for k in ("input_s", "compute_s", "wall_s")}
            medians[mode] = t
            print(f"{mode:8} {t['input_s']:10.6f} {t['compute_s']:11.6f} {t['wall_s']:11.6f}")
    return dict(metadata=metadata, diagnostics=summaries, checks=checks, samples=samples,
                medians=medians, diagnostic_atol=tolerances, parameter_atol=ATOL)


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
    if not all(c["passed"] for c in report["checks"].values()):
        raise SystemExit("Projection comparison failed. Inspect the differences above.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
