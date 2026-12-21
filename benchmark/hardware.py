"""Compare single-step kernels at equal work, reversing case order every other launch."""
import argparse
import csv
import math
import statistics
import subprocess
from pathlib import Path


def collect(binary, nodes, degree, steps, block_rows, reverse):
    cmd = [binary, str(nodes), str(degree), str(steps), str(block_rows), str(int(reverse))]
    output = subprocess.check_output(cmd, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    cases = []
    for row in rows:
        frontier, direction, backend = row["frontier"], row["traversal"], row["backend"]
        cases.append((frontier, direction, backend, int(row["width"])))
        active = nodes if frontier == "dense" else (nodes + 15) // 16
        build, elapsed = float(row["build_s"]), float(row["seconds_per_16"])
        partition = direction == "partition"
        if (int(row["nodes"]) != nodes or int(row["degree"]) != degree
                or int(row["nnz"]) != (nodes - 1) * degree or int(row["active_rows"]) != active
                or int(row["queries"]) != 16 or int(row["steps"]) != steps
                or int(row["block_rows"]) != (block_rows if partition else 0)
                or (int(row["partition_bytes"]) > 0) != partition
                or not math.isfinite(build) or build < 0 or not math.isfinite(elapsed)
                or elapsed <= 0 or not 0 <= float(row["max_abs_error"]) <= 1e-12):
            raise SystemExit(f"invalid measurement: {row}")
    adaptive = {c[3] for c in cases if c[2] == "auto"}
    if len(adaptive) != 1 or not adaptive <= {8, 16}:
        raise SystemExit("unexpected adaptive width")
    expected = {("push", "portable", 1)}
    for direction in ("push", "pull"):
        expected.add((direction, "auto", next(iter(adaptive))))
        expected.update((direction, "portable", w) for w in (4, 8, 16))
        for name in {c[2] for c in cases} & {"neon", "avx2", "avx512"}:
            expected.add((direction, name, 8))
    expected.update(("partition", p, 8) for p in ("destination", "tiled", "reordered"))
    if len(cases) != len(set(cases)) or set(cases) != {
            (f, *case) for f in ("sparse", "dense") for case in expected}:
        raise SystemExit("missing, duplicate or unexpected kernel cases")
    return rows, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "obj/hardware")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 65536, 1048576])
    parser.add_argument("--degree", type=int, default=16)
    parser.add_argument("--steps", type=int, nargs="+", default=[32, 2, 1],
                        help="fixed-input repetitions per group, one value or one per graph")
    parser.add_argument("--block-rows", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=4, help="launches per graph, use even for balance")
    parser.add_argument("--csv", type=Path, required=True, help="save every measurement")
    args = parser.parse_args()
    if args.reps < 1 or args.block_rows < 1 or min(args.steps) < 1:
        parser.error("need positive launch, block and step counts")
    if len(set(args.sizes)) != len(args.sizes) or not 2 <= args.degree < min(args.sizes):
        parser.error("need distinct node counts and 2 <= degree < nodes")
    if len(args.steps) == 1:
        args.steps *= len(args.sizes)
    if len(args.steps) != len(args.sizes):
        parser.error("supply one --steps value or one per graph")
    records = []
    for n, steps in zip(args.sizes, args.steps):
        samples = {}
        for i in range(args.reps):
            reverse = i % 2 == 1
            rows, cases = collect(args.binary.resolve(), n, args.degree, steps, args.block_rows, reverse)
            if i and cases != (list(reversed(samples)) if reverse else list(samples)):
                raise SystemExit("expected reverse launch order")
            for row, case in zip(rows, cases):
                samples.setdefault(case, []).append(float(row["seconds_per_16"]))
                records.append(dict(trial=i + 1, reverse=int(reverse), **row))
        print(f"{n} nodes, median microseconds per 16 queries")
        for (frontier, direction, backend, width), values in samples.items():
            print(f"{frontier:6} {direction:9} {backend:11} {width:2} {1e6 * statistics.median(values):12.2f}")
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
