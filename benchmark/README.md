# PerDif performance benchmark

## Yahoo end-to-end comparison

The [Python driver](yahoo.py) compares the scalar reference and optimized paths in the same executables. It needs Python 3.8 or later and the two commands. From the repository root, build and run

```sh
make -j2
python3 benchmark/yahoo.py --threads 10 --reps 5 --cache both --json yahoo.json
python3 benchmark/yahoo.py --threads 10 --reps 0 --check-scores
```

For a CMake build, add `--bin-dir build`. Use `--workload free`, `--workload dictionary` or `--workload validation` to select one case. The default runs all three. Free and Dictionary use squared error and three steps. Validation evaluates lengths 1 through 10. All use the [bundled Yahoo data](../DATA.md) unless you pass `--input-dir PATH`. The driver verifies the input directory's `SHA256SUMS` when present.

| Mode | Kernels | Candidate input |
| --- | --- | --- |
| `reference` | Scalar, with `-reference` | Text |
| `optimized` | Batched | Text |
| `cached` | Batched | Warm binary cache |

Use `--cache both` (default) for all three modes, `--cache off` for the first two or `--cache warm` for the first and last. Compare reference with optimized to isolate the computational changes and optimized with cached to isolate loading. A separate untimed invocation primes the cache. The driver requires cache hits on subsequent cached runs. It uses temporary directories for results and cache files. To retain the cache, pass `--cache-dir PATH`.

**Measurement.** One untimed check per mode precedes the trials. Each trial launches a fresh process per mode, reversing their order on alternate trials. The driver reports medians in seconds for loading (`input_s`), worker computation (`compute_s`) and the entire process including startup and output (`wall_s`). These are repeated runs with a warm filesystem. The driver requests one BLAS thread and defaults to one CLI worker. Record the CPU, compiler, build options, Git revision and BLAS provider alongside the JSON, which includes executable hashes, platform, actual worker count, raw samples in execution order, medians and checks. Use `--log-dir PATH` to retain each command's console output.

**Correctness.** The driver compares all printed per-user and mean metrics, validation trends, fitted weights and continuation probabilities against the reference. With `--check-scores`, the untimed checks also compare every saved candidate score and target rank, counting ties against the target. The learner saves test predictions. Validation saves scores only at step 6. Score files use ten decimal places, so replaying ranks from them can introduce ties. Timed runs always omit `-save_vals`.

Changed metric or trend lines, changed replayed ranks, or absolute differences above `--atol` (default `1e-8`) in numeric matrices cause a nonzero exit. The JSON records changed rows and maximum absolute differences even below tolerance. Use `--reps 0` to run only the checks.

## Full-precision comparison

[perdif_compare](compare.c) checks scalar and batch calls before any file rounding. Run the following from the repository root.

```sh
make perdif_compare
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./perdif_compare learn -strategy=free -max_walk=3
./perdif_compare learn -strategy=dictionary -max_walk=3
./perdif_compare mselect -max_walk=10
sh benchmark/phases.sh > phases.txt
```

The last command repeats the three comparisons five times. With a CMake build configured with `-DPERDIF_BUILD_BENCHMARKS=ON` and the CLI enabled, use `sh benchmark/phases.sh ./build/perdif_compare`. Enabling `PERDIF_TEST_YAHOO` as well registers all three full-precision checks with CTest.

Each comparison uses one calling thread. It alternates which path runs first on successive groups of eight users, including the final partial group. Fit time includes training walks. Score time includes gathering the candidate scores from the reference catalog. Validation times the walks through all requested steps. Input, query setup, comparisons and output are outside these timers. For a fixed workload, take the median of each `*_s` field across the five passes.

The learner compares all theta and mu entries, then uses each method's own weights and checks every test score. Validation checks every score at each positive walk length. Each comparison also checks the target rank under pessimistic ties, including misses outside the cutoff. The program fails on nonfinite results, changes of rank or a maximum absolute difference above `1e-8`. To examine another case, pass the normal data and strategy options, such as `-input_dir=PATH` or `-bpr_fit`. The comparison always runs both APIs, without writing experiment outputs.

## Recorded Yahoo results

The [raw CLI trials](results/yahoo-m4.json) and [full-precision comparisons](results/phases-m4.txt) accompany the [technical report](../output/pdf/perdif-optimizations.pdf). The measurements used the sources in this revision on an Apple M4 with 16 GiB of memory, macOS 27.2.1, Apple Clang 21.0.0, the default Make flags (`-O3 -std=c11`) and Accelerate. Both paths share the scheduler and projected-gradient solver. The reference column uses this build's scalar API with an explicit candidate design. For the history before the changes, see [655f358](https://github.com/nikolakopoulos/Personalized-Diffusions/tree/655f358d1513587b8b396b71cb42299e6461777a).

| Workload | Scalar, text | Batch, text | Batch, warm cache | Batch speedup, text | Combined speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free, K = 3 | 1.684 s | 1.404 s | 0.601 s | 1.20× | 2.80× |
| Dictionary, K = 3 | 2.888 s | 2.205 s | 1.607 s | 1.31× | 1.80× |
| Validation, K = 10 | 2.452 s | 1.297 s | 0.978 s | 1.89× | 2.51× |

Wall times are medians of five launches using ten workers. Ratios use the unrounded medians. The warm-cache column excludes cache construction. All 87,684 target ranks agreed. The largest absolute candidate score difference was approximately `1.98e-16`. The validation and Free scores matched exactly on this build. Expect timing and floating-point behavior to vary with the graph, machine and BLAS.

As a separate regression check, we built `655f358` with the same Make toolchain and ran the three workloads above with ten workers. The optimized commands produced byte-identical `.theta`, `.mu`, `.results` and `.trend` files on this machine. The comparison excluded the run metadata, which now records the kernel choice and optional cache directory.

### Rebuild the report

The [LaTeX source](../docs/perdif-optimizations.tex) includes the diagrams and tables. With a full TeX Live installation, run

```sh
mkdir -p tmp/pdfs output/pdf
latexmk -pdf -halt-on-error -outdir=tmp/pdfs docs/perdif-optimizations.tex
cp tmp/pdfs/perdif-optimizations.pdf output/pdf/
```

## Synthetic benchmark

Measure model construction, fitting and full-catalog scoring independently. This C11 program uses the public API from one calling thread. It generates the graph and queries in memory, so the measurement needs no dataset or file parsing.

### Run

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

### Workload

Each item links to its successor on a ring. The remaining edges sample distinct offsets in disjoint bands. A fixed sequence seeded with 2019 determines destinations and positive integer weights. The reported density is the fraction of nonzeros in the input matrix, before normalization adds self-loops.

Each query starts from four consecutive items, with the next item as the target and up to 99 subsequent items as negatives. PerDif Free fits the step weights by squared error. Scoring uses the same history and learned weights, returning one score per item. This workload tests computational cost. It does not estimate recommendation quality.

### Interpret the output

- `build_s` measures one call to `perdif_model_create`, excluding graph generation.
- After one warm-up query, fitting and scoring each run complete passes for at least 20 ms. Each rate is the number of users times the pass count divided by the total seconds for that phase. Scoring includes reading one target score per query.
- `checksum` sums the target scores in the last scoring pass. The smoke test produced approximately `0.430563640506` on Apple Accelerate. Small differences across BLAS implementations are possible.
- Outside the timed loops, the final query's scores must be finite, nonnegative and sum to one within `1e-9`. The benchmark also compares candidate scores with the explicit weighted sum from `perdif_walks`. An absolute error above `1e-12` fails the run.

For comparisons, record the commit, CPU, compiler, build flags, BLAS and thread settings. Keep the workload fixed and compare the median of at least five separate invocations. Use the smoke case to verify execution and numerical agreement only.
