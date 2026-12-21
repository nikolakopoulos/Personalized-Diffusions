"""Pair runs of the same isolated-step driver built against two revisions."""
import argparse
import csv
import math
import statistics
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=6, help="pairs of launches per graph")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("need a positive number of repetitions")
    modes = ("baseline", "candidate")
    rows = []
    for nodes, steps in ((4096, 500), (65536, 25), (131072, 12)):
        for trial in range(args.reps):
            for mode in modes if trial % 2 == 0 else reversed(modes):
                binary = getattr(args, mode).resolve()
                output = subprocess.check_output([binary, str(nodes), "16", str(steps)], text=True)
                records = list(csv.DictReader(output.splitlines()))
                cases = {(r["frontier"], r["traversal"]) for r in records}
                if len(records) != 4 or cases != {(f, t) for f in ("sparse", "dense")
                                                 for t in ("push", "pull")}:
                    raise SystemExit(f"missing or duplicate cases from {binary}")
                for row in records:
                    active = nodes if row["frontier"] == "dense" else nodes // 16
                    seconds = float(row["seconds_per_step"])
                    if (int(row["nodes"]) != nodes or int(row["degree"]) != 16
                            or int(row["nnz"]) != (nodes - 1) * 16 or int(row["active_rows"]) != active
                            or int(row["repetitions"]) != steps or not math.isfinite(seconds)
                            or seconds <= 0 or not 0 <= float(row["max_abs_error"]) <= 1e-12):
                        raise SystemExit(f"unexpected measurement from {binary}: {row}")
                    rows.append(dict(trial=trial + 1, mode=mode, **row))
        print(f"{nodes} nodes, median microseconds per step")
        for frontier, traversal in sorted(cases):
            times = [statistics.median(float(r["seconds_per_step"]) * 1e6 for r in rows
                                       if int(r["nodes"]) == nodes and r["mode"] == mode
                                       and r["frontier"] == frontier and r["traversal"] == traversal)
                     for mode in modes]
            a, b = times
            print(f"{frontier:6} {traversal}  {a:9.2f} -> {b:9.2f}  {a / b:.3f}x")
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
