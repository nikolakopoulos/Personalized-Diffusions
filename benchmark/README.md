# PerDif performance benchmark

Measure model construction, fitting and full-catalog scoring independently. This C11 program uses the public API from one calling thread. It generates the graph and queries in memory, so the measurement needs no dataset or file parsing.

## Run

From the repository root, use `make benchmark` for the default workload or build the CMake target to select sizes.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPERDIF_BUILD_BENCHMARKS=ON
cmake --build build --target perdif_benchmark
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

./build/perdif_benchmark 128 8 16 3         # Smoke test
./build/perdif_benchmark                    # Uses 4096 16 256 5
./build/perdif_benchmark 16384 16 1000 5
./build/perdif_benchmark 16384 64 1000 5
```

Arguments are **items**, **outgoing edges per item**, **users** and **maximum walk length K**, in that order. Omit trailing arguments for their defaults. Use positive integers, at least six items and a degree smaller than the number of items. The last two commands vary only the degree.

## Workload

Each item links to its successor on a ring. The remaining edges sample distinct offsets in disjoint bands. A fixed sequence seeded with 2019 determines destinations and positive integer weights. The reported density is the fraction of nonzeros in the input matrix, before normalization adds self-loops.

Each query starts from four consecutive items, with the next item as the target and up to 99 subsequent items as negatives. PerDif Free fits the step weights by squared error. Scoring uses the same history and learned weights, returning one score per item. This workload tests computational cost. It does not estimate recommendation quality.

## Interpret the output

- `build_s` measures one call to `perdif_model_create`, excluding graph generation.
- After one warm-up query, fitting and scoring each run complete passes for at least 20 ms. Each rate is the number of users times the pass count divided by the total seconds for that phase. Scoring includes reading one target score per query.
- `checksum` sums the target scores in the last scoring pass. The smoke test produced approximately `0.430563640506` on Apple Accelerate. Small differences across BLAS implementations are possible.
- Outside the timed loops, the final query's scores must be finite, nonnegative and sum to one within `1e-9`. The benchmark also compares candidate scores with the explicit weighted sum from `perdif_walks`. An absolute error above `1e-12` fails the run.

For comparisons, record the commit, CPU, compiler, build flags, BLAS and thread settings. Keep the workload fixed and compare the median of at least five separate invocations. Use the smoke case to verify execution and numerical agreement only.
