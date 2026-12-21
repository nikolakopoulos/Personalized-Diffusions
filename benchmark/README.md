# PerDif performance benchmark

For test coverage, failure recovery and kernel validation, see the [Phase X study](#production-coverage-and-mutations).

## Yahoo end-to-end comparison

See [projection benchmarks](#projection-benchmarks) for equivalent implementations and [production hull benchmarks](#production-hull-solver) to measure speed and rank changes. The [Python driver](yahoo.py) compares the scalar reference and optimized paths in the same executables. It needs Python 3.8 or later and the two commands. From the repository root, build and run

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

## Projection benchmarks

The [projection driver](projection.py) isolates the effect of changing the simplex projection. It keeps the same batched graph walks, reduced Gram matrix, projected-gradient iteration, loss, candidates, worker count and cache policy. The three paths run in the **same executable**.

| `-projection` | Threshold search | Explicit SIMD |
| --- | --- | --- |
| `baseline` | Full search on every iteration, as in Phase II | No |
| `reuse` | Verify the previous active set and repeat the search on a miss | No |
| `auto` | Same verified reuse | NEON on AArch64, SSE2 when available on x86, otherwise portable C |

Build and reproduce the Phase III measurements from the repository root.

```sh
make -j2 all perdif_compare
python3 benchmark/projection.py --threads 1 --reps 6 --json projection-m4-1.json
python3 benchmark/projection.py --threads 10 --reps 6 --json projection-m4-10.json
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./perdif_compare projection -strategy=dictionary -max_walk=3 -projection=auto
./perdif_compare projection -strategy=dictionary -max_walk=3 -projection=reuse
```

The Python driver defaults to Dictionary, squared error and three steps. It verifies the bundled manifest, primes a private cache, then checks each policy with [per-user diagnostics](../DATA.md#fit-diagnostics). Each checked run must hit both cache files. The checks require identical printed metrics, iteration counts and stopping reasons. Absolute tolerances are `1e-12` for printed parameters and numeric diagnostics, relaxed to `1e-10` for the pairwise objective. The number of reused projections may differ. The denominator for reuse is all projected steps, including the first step of every fit.

Timed passes disable diagnostics and optional prediction dumps. Each trial rotates the starting policy, so with six repetitions each policy runs twice in each position. The JSON includes the raw trial order, medians, host architecture, binary and manifest hashes, metadata, timing samples and diagnostic summaries. Use `--reps 0` for correctness checks only. To vary the problem, pass `--strategy ppr`, `--strategy hk`, `--max-walk K`, `--pairwise` or `--input-dir PATH`. Use `--bin-dir build` for CMake.

The two C commands compare the batch baseline directly against each optimized policy. They check per-user stopping, certificates, weights, continuation probabilities and every test score and rank before rounding. Their fit timers **include diagnostics**. Use the Python driver for performance comparisons. CTest also runs the full baseline versus auto comparison when both Yahoo tests and benchmarks are enabled.

### Phase III results

The [one-worker trials](results/projection-m4-1.json), [ten-worker trials](results/projection-m4-10.json) and [full-precision checks](results/projection-comparison-m4.txt) use the Make build with Apple Clang 21.0.0, `-O3 -std=c11` and Accelerate on the same Apple M4. The automatic backend used NEON.

| Workers | Baseline compute | Reuse compute | Auto compute | Compute speedup | Wall speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.458 s | 4.287 s | 4.047 s | 1.60× | 1.54× |
| 10 | 1.372 s | 1.111 s | 1.027 s | 1.34× | 1.25× |

Speedups compare the unrounded baseline and auto medians within each row. Compute includes training walks, fitting, scoring and evaluation. Median compute gains from NEON alone relative to portable reuse were 1.06× and 1.08×. Their sample ranges overlap. No performance thresholds are used in CI.

The verified set was reused on 10,474,078 of 10,556,709 iterations (99.22%). Of the 7,307 fits, 6,903 met tolerance and 404 reached the iteration limit. The largest reported gap was about `1.93e-7`. These are estimates of possible improvement in the training objective, with the [usual feasibility assumption](../docs/method.md#7-verify-projections-and-check-optimality). Both optimized policies matched the baseline on all 7,307,000 scores and 7,307 ranks before rounding.

The dictionary comparison also passed with OpenBLAS on this Arm machine. As a separate check, we compared the standard and `-save_vals` outputs with a clean build of [Phase II](https://github.com/nikolakopoulos/Personalized-Diffusions/tree/6dfddf63aa22fd5c8722e184d1fee8e34e7753a0) for Dictionary at K = 3. The `.results`, `.theta`, `.mu` and `.pred` files were byte-identical. The addition of projection options changes the TSV metadata.

For the additional pairwise comparisons in the recorded log, use the same BLAS limits and run

```sh
for method in ppr hk dictionary; do
    ./perdif_compare projection -strategy="$method" -max_walk=3 -bpr_fit
done
```

## Production hull solver

Use [hull.py](hull.py) to compare the installed learner's two solver choices. Both runs use the same executable, profile family, loss, candidates, projection policy and worker count. For the earlier four-method study, see [experimental solvers](#experimental-solvers).

```sh
make -j2 all perdif_compare
for n in 1 10; do
    python3 benchmark/hull.py --threads "$n" --reps 4 --json "hull-onehot-m4-$n.json"
    python3 benchmark/hull.py --threads "$n" --reps 4 --pairwise --json "hull-pairwise-m4-$n.json"
done
```

The default workload uses three steps and the combined Dictionary. To change it, pass `--strategy ppr`, `--strategy hk`, `--max-walk K` or `--input-dir PATH`. For CMake use `--bin-dir build`. The timing driver needs only `perdif_learn`. Use `--reps 0` for diagnostic checks only.

**Protocol.** The driver checks the input manifest when present, requests one BLAS thread, primes a temporary candidate cache and requires both cache hits on subsequent runs. An untimed diagnostic run per solver checks the certificate of every accepted hull solution and counts restarts. Each timed pair launches two fresh processes with alternating order. Both omit diagnostics and score dumps. Each process must reproduce its own diagnostic pass's printed weights, continuations and per-user metrics. Rank changes between solvers are expected. The JSON records the host, executable and manifest hashes, actual worker count, diagnostics summaries, printed metrics, raw timings and medians.

**Timing.** Compute measures worker execution, including validation walks, fitting, any retries, test scoring and evaluation. Wall time also includes startup, reading the data and writing results. Speedups divide the unrounded projected median by the hull median. These runs used the default Make build with Apple Clang 21.0.0, Accelerate and macOS 27.2.1 on an Apple M4 with 16 GiB of memory. The four links lead to the individual trials.

| Loss | Workers | Projected compute | Hull compute | Compute speedup | Projected wall | Hull wall | Wall speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [One-hot](results/hull-onehot-m4-1.json) | 1 | 3.984 s | 1.404 s | 2.84× | 4.238 s | 1.662 s | 2.55× |
| [One-hot](results/hull-onehot-m4-10.json) | 10 | 0.800 s | 0.238 s | 3.36× | 1.073 s | 0.529 s | 2.03× |
| [Pairwise](results/hull-pairwise-m4-1.json) | 1 | 1.765 s | 1.470 s | 1.20× | 2.013 s | 1.718 s | 1.17× |
| [Pairwise](results/hull-pairwise-m4-10.json) | 10 | 0.291 s | 0.255 s | 1.14× | 0.565 s | 0.524 s | 1.08× |

At three steps the best individual profile already passed the test for 6,743 of 7,307 users with one-hot loss and 7,306 with pairwise loss. Across users the hull method took 4,644 transfers and one transfer, respectively. Neither workload needed a restart. A separate [five-node regression](../tests/integration/test_cli.py) reaches the 4,096-transfer cap and checks the projected retry against a direct projected run.

### Compare production ranks at full precision

The [C comparison](compare.c) fits both solvers through the public batch API with diagnostics on one calling thread. It checks feasibility and objective differences against the two gaps, allowing for roundoff in the direct residual sums. It checks that any projected retry agrees with the baseline and reports changed ranks and top-10 hit decisions before rounding. Use these runs for numerical checks and the paired CLI trials above for timing.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
{
    for strategy in dictionary ppr hk; do
        ./perdif_compare hull -strategy="$strategy" -max_walk=3
        ./perdif_compare hull -strategy="$strategy" -max_walk=3 -bpr_fit
    done
    ./perdif_compare hull -strategy=dictionary -max_walk=10
} > hull-comparison-m4.txt
```

[Full-precision results](results/hull-comparison-m4.txt) cover 7,307,000 scores per comparison. With one-hot loss and three steps, 15 Dictionary and 14 heat-kernel target ranks moved, each by one place. PageRank ranks and all three pairwise runs matched. No target crossed the top-ten cutoff. At ten steps the Dictionary one-hot run changed 37 ranks and NDCG@10 fell from 0.3355365 to 0.3354780. The results describe this split and build. See [the report](../output/pdf/perdif-optimizations.pdf#page=13) for the acceptance checks and the two solver layouts.

## Input caching and traversal

[systems.py](systems.py) runs the production Dictionary learner with three steps, one-hot loss, the hull solver and one BLAS thread. Use the same executable for all cases. From the repository root, run

```sh
make -j2
python3 benchmark/systems.py --threads 1 2 4 6 8 10 --reps 4 --json systems.json
```

Use `--bin-dir build` with CMake, `--input-dir PATH` for other inputs and `--reps 0` for the cache build and correctness passes alone. Each requested worker count gets four modes.

| Mode | Warm cache | Traversal |
| --- | --- | --- |
| `candidates` | Candidates only | Push |
| `push` | Candidates, histories and models | Push |
| `auto` | Candidates, histories and models | Automatic |
| `pull` | Candidates, histories and models | Pull |

The first launch builds all cache entries with push. Its `cold` times and the total cache size in bytes are recorded separately. Cold refers to an empty application cache. The driver leaves the operating system file cache alone. Every subsequent launch must hit each requested cache.

One `-profile` pass per mode records elapsed seconds for loading models, histories and candidates, then summed worker seconds for fitting, scoring and evaluation. Worker times can overlap. At the first worker count these passes also compare every saved test score and replayed target rank at CLI precision against the candidate-only push run. All other runs, including the cache build and timed trials, must match that run's printed weights, continuation probabilities and per-user and mean metrics exactly.

Each timed trial launches four fresh processes with profiling and score output disabled. The starting mode rotates by one position per trial. Multiples of four balance the order. The JSON includes requested and actual worker counts, platform, executable and input manifest hashes, checks, phase profiles, raw samples and medians for input, computation and end-to-end wall time.

### Phase V results

The [raw trials](results/systems-m4.json) used Apple Clang 21.0.0, the default Make flags (`-O3 -std=c11`), Accelerate and macOS 27.2.1 on a 10-core Apple M4 with 16 GiB of memory. The first launch took 1.497 s wall time with one worker, including 0.631 s of input and cache construction. The following medians exclude this launch. Compare columns within this study because the earlier solver study used a separate set of runs.

| Workers | Candidates only, push (s) | All inputs, push (s) | All inputs, pull (s) | All inputs, auto (s) | Wall speedup, first vs last |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.867 | 0.851 | 0.737 | 0.639 | 1.36× |
| 2 | 0.498 | 0.483 | 0.423 | 0.372 | 1.34× |
| 4 | 0.332 | 0.310 | 0.290 | 0.260 | 1.28× |
| 6 | 0.292 | 0.275 | 0.248 | 0.224 | 1.31× |
| 8 | 0.275 | 0.257 | 0.231 | 0.204 | 1.35× |
| 10 | 0.261 | 0.238 | 0.213 | 0.202 | 1.29× |

At ten workers, adding the history and model caches reduced median input time from 102 to 79 ms with push fixed. Switching from push to auto with all inputs cached reduced median compute time from 140 to 101 ms. Use the unprofiled medians for scaling. The first worker count's profile includes copying saved scores in the evaluation phase.

### Compare traversals at full precision

`perdif_compare traversal` loads one copy of the split from text with push and another with the requested input and traversal options. Both sides use the same batch solver and loss. The default comparison uses automatic traversal and projected gradient. A rank change or an absolute difference above `1e-12` in any weight, continuation probability or candidate score fails the command.

```sh
make -j2 perdif_compare
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for mode in auto pull; do
  for solver in hull projected; do
    for loss in '' '-bpr_fit'; do
      ./perdif_compare traversal -strategy=dictionary -solver="$solver" \
        -max_walk=3 $loss -traversal="$mode" -cache_dir=data/out/yahoo-cache -cache_inputs
    done
  done
done
```

All [eight comparisons](results/traversal-checks-m4.txt) agreed exactly on 7,307,000 scores and 7,307 ranks each. Use the [systems driver](systems.py) for timings. The C comparison alternates paths within each block and holds both data copies in memory.

### Isolate graph traversal

```sh
make obj/benchmark_run
./obj/benchmark_run --traversal 4096 16 128 5
./obj/benchmark_run --traversal 65536 16 64 2
./obj/benchmark_run --traversal 65536 16 64 6
./obj/benchmark_run --traversal 65536 64 64 6
```

The CMake executable is `perdif_benchmark`. All three policies use the same synthetic graph and four-item histories described below. The benchmark times one construction per model, keeps all three models resident, warms each once, then rotates the policy order over five trials on one thread. Each trial times one batched walk over the users. Outside the timer it compares all candidate probabilities from step zero through *K* with the initial push result, requiring finite values and a maximum absolute error of `1e-12`.

The [synthetic runs](results/traversal-m4.txt) show why push remains the default. At 65,536 items and degree 16, two steps took about 3.8 ms with either push or auto, while auto added 4.6 ms of construction. Six steps took 52.4 ms with push and 44.1 ms with auto. The [report](../output/pdf/perdif-optimizations.pdf#page=15) explains the index size and direction choice.

## Parallel candidate loading

[Phase V-D](../output/pdf/perdif-optimizations.pdf#page=18) compares one, two and four input threads. `--threads` sets the compute worker counts for the experiment. Each fresh process completes loading before starting computation. The learner uses Yahoo Dictionary with three steps, one-hot loss, the hull solver, automatic traversal and one BLAS thread.

```sh
make -j2 all perdif_compare
python3 benchmark/systems.py --candidate-loading --threads 1 4 10 --reps 6 \
  --json candidates.json
```

The driver checks the data manifest when present and starts from a separate empty cache for each input budget. The three cache builds must agree on the SHA-256 digest of every file. The cold samples run once each in fixed order and do not enter the medians. All subsequent runs reuse the serial build. Use `--reps 0` to run only the builds and correctness checks.

At each compute worker count the driver profiles each input budget, checks the numbers of split readers and checksum helpers, then times fresh processes with profiling and score output off. Each trial rotates the starting budget. A multiple of three repetitions balances the order. The driver rejects cache misses and thread creation failures on these warm runs. It checks weights, continuation probabilities, per-user results and mean metrics throughout. The first set of profiles also compares the saved scores and ranks at CLI precision.

### Measured loading and wall time

The [54 raw trials and profiles](results/candidates-m4.json) used Apple Clang 21.0.0, the default Make flags, Accelerate and macOS 27.2.1 on a 10-core Apple M4 with 16 GiB of memory. Each entry shows **input / wall time in milliseconds**. Ratios use the unrounded medians.

| Compute workers | 1 input thread | 2 input threads | 4 input threads | Input speedup, 1 to 4 | Wall speedup, 1 to 4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 66.9 / 616.6 | 38.2 / 599.4 | 26.3 / 581.2 | 2.54× | 1.06× |
| 4 | 67.3 / 233.2 | 45.5 / 217.4 | 27.0 / 193.4 | 2.49× | 1.21× |
| 10 | 69.8 / 182.2 | 41.7 / 155.3 | 31.0 / 142.0 | 2.25× | 1.28× |

Each mode uses the same buffered source reader and compact-ID decoding loop. The comparison isolates the input budget within this build. Results may differ on storage with lower read concurrency. Use [the profile fields](../DATA.md#outputs) to distinguish elapsed candidate time from overlapping checksum, decoding and validation work.

### Verify parallel loading before rounding

The following commands prime the cache with serial input and compare four input threads plus automatic traversal against serial text input plus push. Both paths in each comparison use the same loss and solver. Use a fresh directory for a cold build.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cache=$(mktemp -d)
./perdif_learn -input_threads=1 -cache_dir="$cache" -cache_inputs \
  -strategy=dictionary -solver=hull -max_walk=3 -output_dir="$cache/output"
for solver in hull projected; do
  for loss in '' '-bpr_fit'; do
    ./perdif_compare traversal -strategy=dictionary -max_walk=3 -solver="$solver" \
      $loss -traversal=auto -input_threads=4 -cache_dir="$cache" -cache_inputs
  done
done
```

The [four comparisons](results/candidate-checks-m4.txt) found zero maximum differences in fitted weights, continuation probabilities and 7,307,000 test scores per run. All 7,307 target ranks agreed in every run.

## Training walk reuse

[Phase VI](../output/pdf/perdif-optimizations.pdf#page=20) compares ordinary test scoring and `-reuse_walks` in one executable. The [driver](reuse.py) uses the Yahoo Dictionary fit, automatic traversal, four input threads and one BLAS thread. Each worker count gets six paired trials with a warm cache. Each pair alternates which mode goes first. All timed launches omit profiling and prediction files.

```sh
make -j2 all perdif_compare
python3 benchmark/reuse.py --threads 1 4 10 --reps 6 --json reuse.json
```

The first launch builds a private cache. Untimed profiles compare saved parameters, per-user metrics, prediction files and ranks against the first fresh profile in original user order. Scores may move by one unit in the last printed decimal place plus conversion roundoff. Ranks must match. Timed runs check the other outputs and cache hits after each launch. Use `--reps 0` for checks only, `--max-walk K` to change the horizon, `--pairwise` for the alternative loss and `--solver projected` for the default solver.

### Phase VI results

The [36 timed launches and profiles](results/reuse-m4.json) used three steps, one-hot loss and the hull solver on the same M4 and build configuration as the parallel input study. All times are medians in milliseconds. Compute includes grouping, fitting, scoring, evaluation and restoration of user order. Wall time also includes process startup, cache reads and output. Speedups divide the unrounded fresh median by the reuse median.

| Workers | Fresh compute | Reuse compute | Speedup | Fresh wall | Reuse wall | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 533.3 | 410.7 | 1.30× | 576.6 | 452.1 | 1.28× |
| 4 | 149.9 | 115.0 | 1.30× | 191.2 | 155.9 | 1.23× |
| 10 | 94.7 | 73.0 | 1.30× | 135.7 | 113.0 | 1.20× |

All 7,307 histories qualified. In 645 complete groups, eight users shared one added-item walk. The extra training landings occupied 250 KiB per worker. Scarce repeated items, frequent replays or longer walks can reduce the benefit. Inspect the [profile counters](../DATA.md#outputs) on your data.

### Verify reuse before rounding

The [C comparator](compare.c) checks both public paths on the same grouped queries, independently of the CLI output checks. It fails on any change to weights, continuations or target ranks, any nonfinite difference or a maximum absolute score error above `1e-12`. The kernel timers omit grouping, input and output. Use the driver above for wall time.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cache=$(mktemp -d)
for solver in hull projected; do
  for loss in '' '-bpr_fit'; do
    ./perdif_compare reuse -strategy=dictionary -max_walk=3 -solver="$solver" \
      $loss -traversal=auto -input_threads=4 -cache_dir="$cache" -cache_inputs
  done
done
for k in 1 10; do
  ./perdif_compare reuse -strategy=dictionary -max_walk="$k" -solver=hull \
    -traversal=auto -input_threads=4 -cache_dir="$cache" -cache_inputs
done
```

In [six comparisons](results/reuse-checks-m4.txt), all 43,842 target ranks matched and the largest absolute difference across 43,842,000 scores was `1.041e-17` or less. The [tie safeguard](../docs/method.md#10-reuse-training-walks) returned fresh scores for 227 users at one step and six users in each three-step pairwise comparison. All other rows used the combined walks.

## Cross-batch walk reuse

[Phase VII](../output/pdf/perdif-optimizations.pdf#page=22) adds `-reuse_tiles=N`. The learner prepares one trajectory per distinct eligible validation item per model, then gathers the corrections using each user's candidates and weights. The [scheduler](../docs/method.md#11-share-item-walks-across-batches) limits a tile to *N* items. The default CLI still scores a fresh test walk.

```sh
make -j2 all perdif_compare
python3 benchmark/reuse.py --tiles 8 --threads 1 4 10 --reps 6 --json tiles-8.json
for limit in 1 32; do
  python3 benchmark/reuse.py --tiles "$limit" --threads 1 10 --reps 6 \
    --json "tiles-$limit.json"
done
```

Adding `--tiles` to the [Phase VI driver](reuse.py) compares fresh test walks, within-batch reuse and tiled reuse in the same executable. Each set of six trials uses all six permutations of the three modes. The driver independently counts distinct eligible targets from the original text files, verifies the number of correction walks and checks the response buffer size against the item limit. Untimed profiles compare every saved prediction and rank in original user order. Timing includes scheduling, response construction and scoring. The cold cache build, profiling and prediction output stay outside the timed launches.

### Phase VII results

The [eight-item experiment](results/tiles-8-m4.json) used the same M4, Make flags and Yahoo setup as Phase VI, with the hull solver, three steps, one-hot loss, automatic traversal, a warm cache, four input threads and one BLAS thread. Each cell shows median **compute / wall time in milliseconds** over six launches. Each percentage compares unrounded wall medians in the same row.

| Workers | Fresh | Within batch (VI) | Tiled (VII) | Saved vs VI | Saved vs fresh |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 537.2 / 577.6 | 403.3 / 441.9 | 361.4 / 401.7 | 9.1% | 30.5% |
| 4 | 149.2 / 190.4 | 115.0 / 156.1 | 102.9 / 145.9 | 6.5% | 23.4% |
| 10 | 94.4 / 134.8 | 72.8 / 112.6 | 66.6 / 107.3 | 4.7% | 20.4% |

All 7,307 histories qualified. Phase VI used 645 shared corrections and 2,147 independent ones. Tiled scoring used 953 corrections in 120 tiles. The 65.9% reduction in trajectories affects only part of the workload. Users still require individual training walks, fits and score gathers.

### Tile size and memory

The three studies below had separate baselines, with 126 timed launches in total. Positive changes indicate slower wall time. `peak_bytes` measures the largest single tile's response array. Multiply by the number of active workers for an upper bound on all live response arrays. Each worker also needs the [paired workspace](../docs/library.md#fit-and-score-paired-queries).

| Item limit | Tiles | Peak KiB | 1 worker vs VI | 10 workers vs VI |
| ---: | ---: | ---: | ---: | ---: |
| [1](results/tiles-1-m4.json) | 953 | 77.6 | +11.4% | +4.3% |
| [8](results/tiles-8-m4.json) | 120 | 621 | −9.1% | −4.7% |
| [32](results/tiles-32-m4.json) | 30 | 2,484 | −10.8% | +2.8% |

An item limit of one can leave many eight-user batches underfilled. Larger tiles increase memory pressure and reduce the number of independent jobs. Start with eight for this workload and check the trade-off on the intended machine. If few targets repeat, the preparation and gathering costs can outweigh the savings.

### Check tiled scores at full precision

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cache=$(mktemp -d)
for solver in hull projected; do
  for loss in '' '-bpr_fit'; do
    ./perdif_compare reuse -reuse_tiles=8 -strategy=dictionary -max_walk=3 \
      -solver="$solver" $loss -traversal=auto -input_threads=4 \
      -cache_dir="$cache" -cache_inputs
  done
done
for k in 1 10; do
  ./perdif_compare reuse -reuse_tiles=8 -strategy=dictionary -max_walk="$k" \
    -solver=hull -traversal=auto -input_threads=4 -cache_dir="$cache" -cache_inputs
done
```

The [six full-precision comparisons](results/tiles-checks-m4.txt) used the same grouped queries on both sides with one calling thread. All weights, continuations and 43,842 target ranks matched fresh scoring. The maximum absolute difference across 43,842,000 scores was about `1.04e-17`. The comparator includes tile creation in `reuse_s` and excludes planning, input and output. Use the Python experiment to measure end-to-end performance.

## Sparse propagation kernels

[Phase VIII](../output/pdf/perdif-optimizations.pdf#page=24) changes the [graph layout](../docs/library.md#choose-a-traversal) and [sparse update loops](../src/diffusion/propagate.c). To compare against [Phase VII](https://github.com/nikolakopoulos/Personalized-Diffusions/commit/f864711f8020529cd3a4d24079576bbc462e57bb), build both revisions with the same compiler and flags. The commands below use a temporary copy of the old sources. Only its benchmark entry point is replaced, so the identical step driver runs against each revision's private headers and library.

```sh
set -e
base=$(mktemp -d)
git archive f864711f8020529cd3a4d24079576bbc462e57bb -- \
  Makefile include src cli benchmark/benchmark.c | tar -xf - -C "$base"
cp benchmark/propagation.c "$base/benchmark/benchmark.c"
make -C "$base" -j2 all obj/benchmark_run
make -j2 all obj/propagation
python3 benchmark/propagation.py "$base/obj/benchmark_run" obj/propagation \
  --reps 6 --csv propagation.csv
for reps in 6 20; do
  python3 benchmark/kernels.py --baseline-bin-dir "$base" --tiles 8 \
    --threads 1 4 10 --reps "$reps" --json "kernels-$reps.json"
done
```

Run from the repository root with the Phase VII commit available locally. The temporary directory can be discarded afterwards. For a single build, `./obj/propagation 4096 16 500` takes nodes, degree and steps per launch. With CMake, enable `PERDIF_BUILD_BENCHMARKS` and use `perdif_propagation`. For a check of two learner builds without timing, use `kernels.py` with `--reps 0`.

### Isolated step

[The C driver](propagation.c) generates a deterministic weighted graph (seed 2019), with two explicit self-loops at node zero, one isolated final node and 16 edges per other row in the study. Each launch checks all eight lanes against an independent scalar scatter on the original CSR before and after timing. Only propagation is timed. The input stays fixed for all steps so a sparse frontier cannot become dense.

[The paired driver](propagation.py) alternates launch order for six pairs per graph. The table shows medians of per-launch mean step times in **microseconds**, Phase VII / VIII. Each row uses the same graph and input in both builds. Sparse inputs activate every sixteenth source. Dense inputs activate every source. All [144 recorded measurements](results/propagation-m4.csv) had zero maximum absolute error.

| Nodes | Steps per case | Sparse push | Dense push | Sparse pull | Dense pull |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 500 | 34.64 / 31.84 | 183.80 / 181.21 | 120.99 / 114.42 | 125.72 / 115.20 |
| 65,536 | 25 | 735.62 / 573.74 | 3,580.68 / 3,291.90 | 2,715.22 / 2,271.72 | 2,629.54 / 2,294.94 |
| 131,072 | 12 | 2,146.79 / 1,773.67 | 7,797.37 / 7,682.62 | 6,485.96 / 5,699.46 | 6,484.29 / 5,665.71 |

The first two graphs use 16-bit endpoints and the largest uses 32 bits. On the 65,536-node graph, sparse push took 22.0% less time and dense pull took 12.7% less. Dense push gains were smaller. The table measures all kernel changes together. Array sizes give a storage bound, while cache misses and bandwidth depend on the machine.

### Yahoo learner

[The two-build driver](kernels.py) fixes Dictionary, one-hot loss, the hull solver, three steps, automatic traversal, eight-item tiles, four input threads and one BLAS thread. The first baseline launch primes all five input caches. Both executables then use those entries. At each worker count, untimed profiles check identical tile and reuse counts, saved scores and target ranks. Timed launches alternate which build goes first and disable profiling and prediction output. Every launch checks the printed parameters and metrics. The JSON files include binary and input hashes, cache checksums, phase profiles, medians and individual samples.

Both the synthetic and Yahoo runs used the same 10-core Apple M4, 16 GiB, macOS 27.2.1, Apple Clang 21.0.0, default Make flags (`-O3 -std=c11`) and Accelerate. Rebuild both binaries for a comparison on your machine. Compare medians within a study. The earlier Phase VII table was measured in a separate session.

In the [first six pairs](results/kernels-m4.json) per worker count, median wall time fell 7.2% at one worker and 12.3% at ten. It **rose 8.6% at four**, with individual launches spanning 284–708 ms across the two builds. To check the variability, the [longer run](results/kernels-repeat-m4.json) used 20 new pairs at each count. The two studies remain separate. Entries below show median **compute / wall milliseconds** from the longer run. Savings use unrounded medians. The last column counts pairs where the Phase VIII process finished sooner.

| Workers | Phase VII | Phase VIII | Compute saved | Wall saved | Faster wall time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 709.6 / 793.4 | 661.8 / 741.8 | 6.7% | 6.5% | 20/20 |
| 4 | 228.7 / 314.4 | 210.2 / 293.2 | 8.1% | 6.7% | 17/20 |
| 10 | 167.2 / 252.2 | 141.5 / 232.3 | 15.4% | 7.9% | 18/20 |

All 7,307,000 saved scores and 7,307 target ranks matched at each worker count. The executable comparisons use the CLI's ten decimal places. The isolated step checks use unrounded doubles. Yahoo's 114,886 edges and 3,312 nodes need 2.27 MiB for both orientations plus the diagonal, down from 3.58 MiB. This counts the arrays owned by the model, excluding metadata and workspaces.

## Hardware-aware diffusion

[Phase IX](../output/pdf/perdif-optimizations.pdf#page=26) measures a single fit and score run. The [workspace](../docs/library.md#configure-batched-propagation) can choose a batch width or use a fixed one. The [push and pull controls](../DATA.md#choose-batch-width-and-kernels) are independent. To reproduce the comparison, run from the repository root with the merged [Phase VIII commit](https://github.com/nikolakopoulos/Personalized-Diffusions/commit/7e8989db556fd17ae97ec7af3dee9c1e84932533) available locally.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base=$(mktemp -d)
git archive 7e8989db556fd17ae97ec7af3dee9c1e84932533 -- \
  Makefile include src cli | tar -xf - -C "$base"
make -C "$base" -j2 all
make -j2 all obj/hardware perdif_compare

python3 benchmark/hardware.py --sizes 256 4096 65536 131072 1048576 \
  --steps 1024 64 5 2 1 --degree 16 --block-rows 1024 --reps 4 --csv hardware.csv
python3 benchmark/hardware.py --sizes 4096 65536 131072 \
  --steps 128 12 6 --reps 8 --csv hardware-repeat.csv
for rows in 256 4096; do
  python3 benchmark/hardware.py --sizes 65536 131072 --steps 6 3 \
    --block-rows "$rows" --reps 4 --csv "hardware-block-$rows.csv"
done

python3 benchmark/kernels.py --baseline-bin-dir "$base" --tiles 8 \
  --batch-width auto --push-kernel auto --pull-kernel auto \
  --threads 1 4 10 --reps 10 --json dispatch.json
python3 benchmark/kernels.py --baseline-bin-dir "$base" --tiles 8 \
  --batch-width 8 --push-kernel native --pull-kernel portable \
  --threads 1 4 10 --reps 10 --json dispatch-native.json
```

Use `--sizes 4096 --steps 64 --reps 2` for a quick check. The million-node case can require **over 1 GiB** of memory. The CMake target is `perdif_hardware` with `PERDIF_BUILD_BENCHMARKS=ON`. Pass the executable to `hardware.py --binary`. The [C driver](hardware.c) also accepts `nodes degree steps [block_rows [reverse]]` directly. For stable comparisons run the studies individually, keep the same compiler and flags for both builds and avoid other heavy workloads.

### Width and SIMD

Each [launch](hardware.py) processes the same 16 queries across methods, in groups of 1, 4, 8 or 16. The input for each query is fixed, and different queries have different positive values. All use the [Phase VIII graph generator](#isolated-step) and the same active rows. The driver sums the average time for every group required to process 16 queries. It excludes allocation, building layouts, seeding and verification. Each group is checked against a separate source-ordered scalar scatter before and after timing. A nonfinite result or absolute error above `1e-12` fails the run.

Each launch tests portable C, all available eight-lane SIMD kernels and the automatic policy. It forces the direction to isolate each kernel. Scalar propagation always pushes. The `auto` rows use the workspace capacity chosen before timing. Timings include any per-step activity test. Forward and reverse case order alternate between launches. The raw CSV gives the width, active rows, steps, errors, build times and bytes in each extra layout.

The [main study](results/hardware-m4.csv) used a 10-core Apple M4, 16 GiB, macOS 27.2.1, Apple Clang 21.0.0, `-O3 -std=c11` and Accelerate. The reported L1 data budget was 64 KiB. This machine ran NEON. The x86 paths require separate measurements on AVX2 and AVX-512F hardware. Automatic dispatch there stays portable.

Median **microseconds per 16 queries** across four launches. Each pair gives portable eight-lane / automatic time. The 256-node case uses 16 lanes automatically. All larger graphs use eight, with NEON selected for sparse push. A negative saving means a longer run.

| Nodes | Sparse push | Time saved | Dense pull | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 2.61 / 2.49 | 4.8% | 8.96 / 7.52 | 16.1% |
| 4,096 | 59.53 / 48.29 | 18.9% | 226.30 / 229.87 | −1.6% |
| 65,536 | 1,335.80 / 1,060.20 | 20.6% | 5,039.90 / 6,896.80 | −36.8% |
| 131,072 | 5,152.75 / 3,821.75 | 25.8% | 13,476.50 / 12,725.25 | 5.6% |
| 1,048,576 | 72,674.50 / 55,929.50 | 23.0% | 415,163.50 / 443,320.00 | −6.8% |

At 65,536 nodes automatic dense pull varied from 5.33 to 8.52 ms, even though it ran the same portable inner loop. A [separate eight-launch repeat](results/hardware-repeat-m4.csv) increased the steps per group to 128, 12 and 6 on 4,096, 65,536 and 131,072 nodes. Automatic sparse push saved 14.9%, 18.6% and 10.5%. Dense pull saved 2.8% on the smallest of those three and took 2.6% and 24.0% longer on the other two. These runs support the sparse push choice on this machine. The dense timings are too variable to justify enabling explicit pull by default.

### Destination locality

The [benchmark layouts](partition.c) operate at width eight and preserve the original addition order for each destination. Destination blocking stores edges in source order within each destination range. The two-dimensional variant additionally groups by source band. Reordered pull visits destinations in a block by their first incoming source. All three assume an existing transpose and use 32-bit node IDs for new indices. None adds storage to production models.

At 1,048,576 nodes, 16,777,200 edges and 1,024 rows per block, each output block spans 64 KiB. The table reports the extra persistent arrays and descriptor on the measured build, the median of eight constructions (two per launch), and four-launch median **milliseconds per 16 queries**. Build time is excluded from the step columns.

| Layout | Extra MiB | Build ms | Sparse ms | Dense ms |
| --- | ---: | ---: | ---: | ---: |
| Portable push | 0 | — | 72.7 | 487.3 |
| Portable pull | 0 | — | 440.9 | 415.2 |
| Destination blocks | 256 | 71.8 | 513.8 | 502.4 |
| Two-dimensional tiles | 256 | 94.3 | 498.7 | 500.4 |
| Reordered pull | 4 | 81.5 | 633.2 | 568.4 |

For nonempty graphs, the edge layouts cost `40 + 16 × nnz` bytes each. Reordered pull needs `40 + 4 × nodes`. Temporary storage during construction is one or two counters per block, respectively, for the edge layouts and up to one eight-byte key per row in one block for reordered pull, excluding allocator and sorting overhead. Each counter is eight bytes here. Worker state at this scale is 16, 64, 128 or 256 MiB for widths 1, 4, 8 and 16.

Even before construction, the fastest partitioned dense step at one million nodes took 20.5% longer than portable pull. On 65,536 and 131,072 nodes, [256-row](results/hardware-block-256-m4.csv) and [4,096-row](results/hardware-block-4096-m4.csv) blocks also lost to portable pull for every dense layout. These are random graphs. Locality may differ on clustered graphs. All 1,680 measurements across the four synthetic studies had zero maximum absolute error.

### Single-run performance on Yahoo

The [two-build protocol](#yahoo-learner) uses a warm cache, Dictionary, one-hot loss, the hull solver, three steps, automatic traversal, eight-item tiles and four input threads. Only the candidate receives the hardware flags. Untimed profiles check every saved score and rank. Ten timed pairs per worker count alternate launch order and verify the parameters and metrics with profiling and saved scores disabled.

The [adaptive run](results/dispatch-m4.json) and [forced native push run](results/dispatch-native-m4.json) each have a separately timed Phase VIII baseline. The second run fixes width eight and portable pull. The table gives median **compute / wall milliseconds** and the number of pairs in which the candidate's wall time was lower. Savings use unrounded wall medians.

| Candidate | Workers | Phase VIII | Phase IX | Wall saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 1 | 654.5 / 733.4 | 655.1 / 729.7 | 0.5% | 6/10 |
| Adaptive | 4 | 210.9 / 297.1 | 207.8 / 288.4 | 2.9% | 6/10 |
| Adaptive | 10 | 144.7 / 232.0 | 142.3 / 225.8 | 2.7% | 7/10 |
| Native push | 1 | 655.4 / 740.8 | 674.9 / 756.6 | −2.1% | 0/10 |
| Native push | 4 | 204.8 / 284.7 | 210.8 / 296.7 | −4.2% | 4/10 |
| Native push | 10 | 144.8 / 237.2 | 145.0 / 233.3 | 1.6% | 5/10 |

The automatic configuration reduced median wall time by 0.5–2.9% and won six or seven of ten pairs per worker count. The effect was small compared with the synthetic sparse-step savings. Forcing NEON push increased median compute time at all three worker counts and lost every one-worker pair on wall time. These data support keeping explicit push selective on this machine.

Yahoo's 3,312 items fall below the automatic NEON threshold. Adaptive mode can narrow short groups while retaining eight lanes for full groups. Each configuration computed 953 correction walks. All 7,307,000 scores saved to ten decimal places and all 7,307 target ranks matched in the untimed profiles.

### Compare kernels before rounding

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cache=$(mktemp -d)
check_hardware() {
  echo "# $*"
  ./perdif_compare hardware -strategy=dictionary -solver=hull \
    -input_threads=4 -cache_inputs -cache_dir="$cache" "$@"
}
for width in auto 1 4 8 16; do
  check_hardware -max_walk=3 -batch_width="$width" -traversal=auto -reuse_tiles=8
done
check_hardware -max_walk=3 -batch_width=8 -traversal=push \
  -push_kernel=native -pull_kernel=portable
check_hardware -max_walk=3 -batch_width=8 -traversal=pull \
  -push_kernel=portable -pull_kernel=native -reuse_walks
check_hardware -max_walk=10 -batch_width=8 -traversal=auto \
  -push_kernel=native -pull_kernel=native -reuse_tiles=8 -bpr_fit
```

The [comparison](compare.c) uses the same solver, traversal policy and reuse mode on both sides. Its reference is the portable eight-lane workspace in the current build. A difference above `1e-12` in any parameter or score, or any changed rank, fails the command. In [all eight checks](results/dispatch-checks-m4.txt) on this M4, every parameter and all 7,307,000 candidate scores agreed exactly with the reference, with zero changes among 7,307 target ranks per check. Other builds can round products differently.

## Production coverage and mutations

Phase X tests the optimized paths against dense walks, checks recovery from failures and verifies SIMD dispatch. The [verification guide](../tests/README.md) includes the commands for both revisions, the sanitizer runs, software x86 checks and the CI gates. For the numerical argument and coverage boundaries, see [pages 29–32 of the report](../output/pdf/perdif-optimizations.pdf#page=29).

```sh
make coverage
python3 tests/mutations.py --json build-mutations.json
```

The measurements used a 10-core Apple M4 with 16 GiB, macOS 27.2.1, Apple Clang 21.0.0, CMake 3.31.10, Python 3.13.11 and Accelerate limited to one thread. Both runs used Clang source coverage with atomic counters on shared Release builds. Each ran the suite for its revision, including the Yahoo comparisons, a synthetic workload and two tests against a relocated installation.

| Production C | [IX lines](results/coverage-ix-m4.json) | [X lines](results/coverage-m4.json) | IX branches | X branches |
| --- | ---: | ---: | ---: | ---: |
| Library | 1,535/1,620 (94.75%) | 1,590/1,620 (98.15%) | 1,144/1,310 (87.33%) | 1,219/1,310 (93.05%) |
| Commands | 1,599/1,666 (95.98%) | 1,637/1,667 (98.20%) | 936/1,055 (88.72%) | 968/1,055 (91.75%) |
| Combined | 3,134/3,286 (95.37%) | 3,227/3,287 (98.17%) | 2,080/2,365 (87.95%) | 2,187/2,365 (92.47%) |

Use atomic counters for both revisions. With ordinary counters, concurrent increments can be lost and LLVM can infer different branch counts from identical inputs. The earlier exploratory measurements used ordinary counters.

Two clean Phase X runs produced identical per-file counts. The new tests covered **107 additional branch outcomes**, including 34 in graph construction and 19 in the cache. Both versions exercised all 188 compiled functions. The denominator includes mapped headers and production sources used by private tests. The new fault harness adds one mapped line in `cli/cache.c`. Excluded files include the test drivers, examples and benchmarks. Each conditional outcome counts separately. These percentages describe a native arm64 build. Hardware-specific code compiled out of that build requires separate checks.

The [mutation run](results/mutations-m4.json) detected 13 of 13 selected edits. It exercised sparse accumulation, self-transition mass, query weights, seeding, compact IDs, two dispatch thresholds, ties, cutoff rank, tile initialization, projection support, hull stopping and tie replay. Each record names the test and the assertion it had to trigger.

## Experimental solvers

[Phase IV](../output/pdf/perdif-optimizations.pdf#page=10) compares four ways to fit mixtures of the **same** diffusion profiles. The [research program](solvers/main.c) is built separately and is never installed. Projected gradient remains the default in the learner. Version 1.3 also offers the hull method through the [production interface](../docs/library.md#choose-a-solver).

| Method | How it fits a user |
| --- | --- |
| `baseline` | Phase III projected gradient with automatic projection, a uniform start, a coordinate-change tolerance of `1e-6` and a 10,000-step limit. |
| `gap` | Also allow a stop every 16 completed projections if the [simplex gap](../docs/method.md#7-verify-projections-and-check-optimality) is at most `--gap-tol` (default `1e-8`). Existing stopping rules still apply. |
| [`active`](solvers/active.c) | Start at the best profile, add the most violating profile and solve on the resulting face. Drop blocking coordinates. Limit the search to four times the profile count in face solves. |
| [`hull`](../src/optimization/hull.c) | Start at the best profile and transfer mass between profiles by pairwise Frank–Wolfe steps in walk space. Skip the profile Gram and allow at most 4,096 transfers. |

The two vertex methods allow exact zeros. Both target a gap of `5e-13` in unaveraged squared loss. The driver recomputes the gap from the returned walk weights and requires at most `1e-12` for these methods. It checks nonnegative coefficients and unit mass to `1e-12`. A failed solve or check restarts from the baseline, with the retry included in the time. An all-zero design keeps the uniform mixture. The gap-only method checks the requested bound on **early stops**. Other returns can have a larger gap.

### Run the comparison

```sh
make -j2 perdif_solvers
run_perdif_study() {
    python3 benchmark/solvers.py --cache-dir=data/out/study "$@"
}
run_perdif_study --reps 4 --json solvers-m4.json
run_perdif_study --reps 4 --pairwise --json solvers-pairwise-m4.json
run_perdif_study --reps 0 --max-walk 10 --json solvers-k10-m4.json
run_perdif_study --reps 0 --gap-tol 1e-10 --json solvers-tight-m4.json
run_perdif_study --reps 0 --gap-tol 1e-7 --json solvers-loose-m4.json
```

For CMake, enable `PERDIF_BUILD_BENCHMARKS` and the CLI, then pass `--bin-dir build`. The [Python driver](solvers.py) accepts `--input-dir PATH`, `--strategy dictionary|ppr|hk` and `--max-walk 1..29`. It defaults to Yahoo Dictionary with three steps and one-hot squared loss. The research baseline always uses the reduced Gram. The library uses this route when the number of lengths is smaller than both the candidate and profile counts, and expands the design otherwise. On the reduced route the driver compares the first block of each model against `perdif_fit_batch` to an absolute weight tolerance of `1e-10`.

**Protocol.** The driver verifies the input manifest when available, requests one BLAS thread and runs one worker. An untimed pass precedes fresh processes with rotating solver order. Use a multiple of four trials to balance positions, or zero to run only the checks. The driver requires all non-timing summaries to match the first pass. The JSON contains the binary and manifest hashes, environment, results, individual samples and medians. The optional input cache sits outside all timers.

- `walk_s` measures shared validation walks and any pairwise row transformation once per block of up to eight users.
- `fit_s` includes quadratic setup, optimization, recovery of walk weights and the final certificate. `score_s` uses each solver's own weights and the expanded test history.
- `compute_s` sums the three timers within a trial. It excludes parsing, evaluation, comparisons and file output. Ratios use unrounded medians. These timings cannot be compared directly with Phase III CLI wall times.

**Validation.** The program checks loss differences from candidate residuals against the two gaps. It compares every held-out score and target rank before rounding, including misses and pessimistic ties. Rank changes are measured outcomes. The JSON reports top-10 HR, ARHR and NDCG, changed hit decisions, maximum rank shift, changes in loss and scores, and fallback counts. `users` counts model–user pairs when several models are supplied. `steps` counts projections, face solves or transfers, with any retry projections recorded separately as `fallback_steps`. `vertices` counts nonflat fits accepted at their starting profile. `mean_support` counts positive stored coefficients, including floored entries for projected gradient.

### Phase IV results

The [one-hot](results/solvers-m4.json) and [pairwise](results/solvers-pairwise-m4.json) Dictionary trials used an Apple M4 with 16 GiB of memory, macOS 27.2.1, Apple Clang 21.0.0, the default Make flags and Accelerate. Each row covers 7,307 users and 7,307,000 test scores at three steps.

| Loss | Solver | Median fit | Fit speedup | Median compute | Compute speedup | Changed ranks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One-hot | Baseline | 2.683 s | 1.00× | 4.060 s | 1.00× | 0 |
| One-hot | Gap | 2.660 s | 1.01× | 4.038 s | 1.01× | 2 |
| One-hot | Active | 0.109 s | 24.53× | 1.470 s | 2.76× | 15 |
| One-hot | Hull | 0.087 s | 30.78× | 1.442 s | 2.82× | 15 |
| Pairwise | Baseline | 0.428 s | 1.00× | 1.774 s | 1.00× | 0 |
| Pairwise | Gap | 0.428 s | 1.00× | 1.772 s | 1.00× | 0 |
| Pairwise | Active | 0.163 s | 2.62× | 1.501 s | 1.18× | 0 |
| Pairwise | Hull | 0.130 s | 3.29× | 1.469 s | 1.21× | 0 |

Both new solvers accepted the best single profile for 6,743 users with one-hot loss and 7,306 with pairwise loss. Neither needed a fallback. With one-hot loss the largest score difference was `9.34e-5`, and every changed rank moved by one. No top-10 hit decision changed. With [ten steps](results/solvers-k10-m4.json) the two solvers each changed 37 ranks and NDCG@10 fell from 0.3355365 to 0.3354780 despite lower training loss.

The extra gap test saved 1.29% of projections at `1e-8` on three-step one-hot fits. A [tighter threshold](results/solvers-tight-m4.json) preserved every rank. A [looser threshold](results/solvers-loose-m4.json) moved 51 ranks and changed one top-10 hit. These are observations on one split. Use projected gradient to reproduce earlier results.

## Recorded Yahoo results for Phases I and II

The [raw CLI trials](results/yahoo-m4.json) and [full-precision comparisons](results/phases-m4.txt) accompany the [technical report](../output/pdf/perdif-optimizations.pdf). These earlier measurements used the [Phase II code](https://github.com/nikolakopoulos/Personalized-Diffusions/tree/6dfddf63aa22fd5c8722e184d1fee8e34e7753a0) on an Apple M4 with 16 GiB of memory, macOS 27.2.1, Apple Clang 21.0.0, the default Make flags (`-O3 -std=c11`) and Accelerate. Both paths share the scheduler and projected-gradient solver. The reference column uses this build's scalar API with an explicit candidate design. For the history before the changes, see [655f358](https://github.com/nikolakopoulos/Personalized-Diffusions/tree/655f358d1513587b8b396b71cb42299e6461777a).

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
