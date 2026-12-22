# PerDif · Personalized Diffusions for Top-N Recommendation

[Quick start](#quick-start) · [Paper (PDF)](https://www.nikolako.net/papers/NBKG_RecSys2019.pdf) · [RecSys 2019](https://doi.org/10.1145/3298689.3346985) · [Method](docs/method.md) · [C API](docs/library.md) · [Data formats](DATA.md) · [Benchmarks](benchmark/README.md) · [Technical report (PDF)](output/pdf/perdif-optimizations.pdf) · [Cite](#citation)

[![PerDif CI](https://github.com/nikolakopoulos/Personalized-Diffusions/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/nikolakopoulos/Personalized-Diffusions/actions/workflows/test.yml)
[![Production C coverage on Apple M4](benchmark/results/coverage-m4.svg)](tests/README.md#measure-production-coverage)

How far should a recommender walk from a user's past interactions? PerDif learns a separate answer for each user. It starts with the items they have seen, walks on an item graph, and learns how much weight to put on each walk length.

Use **libperdif** to fit a user's diffusion and score a catalog in memory. The two threaded commands use the same library to run the [Yahoo experiment](#reproduce-the-yahoo-example) with the included item models.

**What plays next?** (2:14) · [Mathematical companion (PDF, 2 pages)](output/pdf/perdif-math.pdf)

https://github.com/user-attachments/assets/14eb2428-d1a2-4eb0-bd1c-5f765e7fbc39

## Quick start

Use a C11 compiler, GNU Make and CBLAS. On **macOS**, install the Xcode Command Line Tools if needed. The build uses Apple's Accelerate framework. On **Ubuntu or Debian**, run `sudo apt install build-essential libopenblas-dev`. The commands also use POSIX threads.

From the repository root, try the [four-item example](examples/quickstart.c). It builds a directed cycle, fits the walk length on a validation target, adds that target to the history and ranks the remaining items. It reads no files.

```sh
make example
```

```text
Weights for lengths 0, 1, 2: 0.00 1.00 0.00
Unseen items: 2 (0.50), 3 (0.00)
```

In this graph a single step reaches the target, so the model assigns all the weight to length one. See the [C API guide](docs/library.md) to install a static or shared library and link it into your own project with `PerDif::perdif`. The [public header](include/perdif/perdif.h) documents array sizes, ownership and error handling.

## Reproduce the Yahoo example

Build both commands, fit two strategies and run a separate validation search. Give each run its own directory. Reusing a directory replaces files with matching names.

```sh
make
./perdif_learn -dataset=yahoo -strategy=free -max_walk=3 -output_dir=data/out/free-k3
./perdif_learn -dataset=yahoo -strategy=dictionary -max_walk=3 -output_dir=data/out/dictionary-k3
./perdif_mselect -dataset=yahoo -max_walk=10 -output_dir=data/out/validation
```

Each directory contains a run record (`learn.tsv` or `mselect.tsv`) with the configuration and model order. See the [data guide](DATA.md) for how to read the output matrices, supply your own data with `-input_dir` or use a legacy dataset.

The split has 7,307 users and 3,312 items. Each user has one held-out target and 999 sampled negatives in each evaluation set. The table shows test results for the included model and a maximum of three steps.

| Strategy | HR@10 | ARHR@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| `free` | 0.5478 | 0.2871 | 0.3487 |
| `dictionary` | 0.5529 | 0.2901 | 0.3521 |

`perdif_mselect` evaluates each item model in `CV_item_models/` at lengths 1 through 10. With the supplied model, HR peaks at step 2 and both ARHR and NDCG peak at step 3. This is a **validation** search. It prints the winners and writes a trend file. It leaves the contents of `selected_item_models/` unchanged.

HR is the fraction of targets in the top 10. ARHR averages reciprocal ranks, and NDCG discounts each hit by the logarithm of its rank plus one. A miss contributes zero to all three. Ties count against the target. These values describe the bundled split. Comparisons with [RecWalk](https://github.com/nikolakopoulos/RecWalk) require matching the candidate sets and item models first.

## Choose a fitting strategy

For a maximum walk length of *K*, the model fits *K + 1* nonnegative weights that sum to one, including the starting distribution at step zero. The held-out candidates are unseen, so step zero contributes no score to them.

| `-strategy` | How the weights are chosen |
| --- | --- |
| `single-best` (default) | Put all the mass on the step with the smallest loss for this user. |
| `free` | Optimize the step weights directly (PerDif Free). |
| `dictionary` | Mix PageRank and heat-kernel profiles (PerDif Par). |
| `ppr` | Mix only personalized PageRank profiles. |
| `hk` | Mix only heat-kernel profiles. |

By default both tools use `-dataset=yahoo` and `-max_walk=5`. The learner uses squared error. Pass `-bpr_fit` to use the original pairwise squared-error objective. Add `-save_vals` to store candidate scores. Run either command with `-help` to list its options.

Use `-usr_threads=N` to split users across workers, or `-num_threads=N` to divide the worker budget across models and users. When OpenBLAS also starts its own workers, try `OPENBLAS_NUM_THREADS=1` to avoid oversubscribing the CPU.

## Opt in to convex-hull fitting

Projected gradient remains the default for fitting mixtures. Use `-solver=hull` with `dictionary`, `ppr` or `hk` for either squared loss. The [batch C API](docs/library.md#choose-a-solver) supports the same choice.

```sh
./perdif_learn -strategy=dictionary -max_walk=3 -solver=hull -diagnostics \
  -output_dir=data/out/hull-k3
```

The hull solver starts with the best individual profile and transfers weight between profiles until it meets the optimality test. If a fit cannot be certified, it restarts projected gradient for that user. Check the [per-user solver and transfer counts](DATA.md#fit-diagnostics) to identify retries.

In the [Yahoo benchmark](benchmark/README.md#production-hull-solver) with three steps, one-hot loss and one worker, median wall time fell from **4.24 s to 1.66 s** on an Apple M4. Of 7,307 targets, 15 moved one place and none crossed the top-10 cutoff. Keep `-solver=projected` or omit the option to reproduce earlier runs.

## Run repeated experiments

By default the commands process up to eight users together. Each worker reuses its walk buffers and fitting workspace. The learner accumulates test scores only for the requested candidates. The [batch C API](docs/library.md#batch-queries) also supports full-catalog scoring.

- Add `-cache_dir=data/out/yahoo-cache` to reuse [parsed candidate lists](DATA.md#reuse-candidate-lists). The first run builds the cache. Later runs check the original files for changes.
- Add `-cache_inputs` alongside `-cache_dir` to [reuse parsed models and histories](DATA.md#cache-models-and-histories).
- Use `-input_threads=4` to [load and check candidates concurrently](DATA.md#load-candidates-in-parallel) in the learner, or `-input_threads=2` for model selection. The default is serial loading.
- Try `-traversal=auto` for walks that reach most items after a few steps. It builds one [incoming index](docs/library.md#choose-a-traversal) per model and chooses a direction at each step. The default `push` needs less memory.
- Try `-batch_width=auto` to use fewer lanes in short batches and up to 16 for small graphs. You can also [tune push and pull separately](DATA.md#choose-batch-width-and-kernels). The default width stays at eight.
- Add `-reuse_walks` to [reuse training walks](DATA.md#reuse-training-walks) when the only new item in a test history is the validation target. The learner shares that item's walk across users and scores other histories from scratch.
- For repeated validation targets, try `-reuse_tiles=8` in place of `-reuse_walks`. It [shares item walks across batches](DATA.md#share-item-walks-across-batches) and limits the number of stored item trajectories per tile.
- Use `-profile` to [time loading, fitting, scoring and evaluation](DATA.md#outputs). Use `-reference` to compare the default fit with the scalar implementation.
- Read the [technical report](output/pdf/perdif-optimizations.pdf) or its [LaTeX source](docs/perdif-optimizations.tex) for the derivation, memory costs and measured results.

With the hull solver fixed, the [Phase V Yahoo study](benchmark/README.md#input-caching-and-traversal) reduced median wall time from **0.867 s to 0.639 s** with one worker and **0.261 s to 0.202 s** with ten on an Apple M4. The comparison adds model and history caching plus automatic traversal to a warm candidate cache. All 7,307 target ranks agreed. The solver study above used a separate set of runs.

In the [parallel loading benchmark](benchmark/README.md#parallel-candidate-loading), four input threads reduced median input time from **69.8 to 31.0 ms** and wall time from **182.2 to 142.0 ms** with ten compute workers. This comparison used the same executable and a warm cache for both settings. On first use, the command builds the cache.

```sh
./perdif_learn -strategy=dictionary -max_walk=3 -solver=hull \
  -cache_dir=data/out/yahoo-cache -cache_inputs -input_threads=4 -traversal=auto -profile \
  -output_dir=data/out/hull-auto
```

With profiling off, adding `-reuse_walks` to this configuration cut median wall time from **577 to 452 ms** with one compute worker and **136 to 113 ms** with ten in the [Phase VI benchmark](benchmark/README.md#training-walk-reuse). All 7,307 target ranks matched fresh scoring. Scores can differ by roundoff. The flag is optional and the default remains a fresh test walk.

In the [Phase VII comparison](benchmark/README.md#cross-batch-walk-reuse), `-reuse_tiles=8` reduced the number of added-item walks from **2,792 to 953**. Median wall time with one worker fell from **442 to 402 ms** relative to `-reuse_walks` in the same build. The best tile size depends on memory and how often targets repeat.

## Inspect convergence

For Dictionary, PageRank and heat-kernel fits, projected gradient checks whether the active profiles from the last iteration still determine the projection. It repeats the full search when the check fails. The default `auto` policy uses Arm NEON or x86 SSE2 where available and falls back to portable C.

```sh
./perdif_learn -strategy=dictionary -max_walk=3 -diagnostics -output_dir=data/out/convergence
```

The [per-user diagnostics](DATA.md#fit-diagnostics) include the stopping reason, largest change in a coefficient on the last step, squared loss, simplex violation and a bound on possible further loss reduction. The bound helps interpret fits that reach the iteration limit. Diagnostics are optional and never control stopping. See the [projection benchmarks](benchmark/README.md#projection-benchmarks) for separate timings with and without active-set reuse and SIMD.

## Tests and benchmarks

The tests use Python 3.8 or later with only the standard library. Tests write their experiment outputs to temporary directories.

| Command | What it checks |
| --- | --- |
| `make test` | [Fitting](tests/unit/fit.c), [simplex projection](tests/unit/projection.c), [the public API](tests/unit/api.c), the example and [both commands](tests/integration/test_cli.py) on a six-item graph, plus [cache recovery](tests/integration/test_cache.py) and [solver experiments](tests/integration/test_solvers.py) |
| `make test-yahoo` | [Input checksums](data/in/yahoo/SHA256SUMS), all learned weight vectors, the two test results above and the [validation optima](tests/integration/test_yahoo.py) |
| `make coverage` | [Clang coverage](tests/README.md#measure-production-coverage) for the library and commands, with an HTML report and CI thresholds |
| `make mutations` | [Sensitivity to deliberate defects](tests/README.md#measure-sensitivity-to-deliberate-defects) in scoring, fitting, traversal and reuse |
| `make benchmark` | [Build, fit and score timings](benchmark/README.md) on a synthetic graph, with a probability and score consistency check |

The [verification guide](tests/README.md) covers randomized comparisons with a dense walk, allocation and cache failures, concurrency and native SIMD. The coverage badge shows the [Apple M4 measurement](benchmark/results/coverage-m4.json). Each CI run publishes its own report.

Compare the two production solvers with `python3 benchmark/hull.py --threads 1 --reps 4 --json hull.json` after `make`. The [benchmark guide](benchmark/README.md#production-hull-solver) also covers full-precision comparisons.

To compare fresh scoring, within-batch reuse and tiled reuse in the same executable, run `python3 benchmark/reuse.py --tiles 8 --threads 1 4 10 --reps 6 --json tiles.json`. The [benchmark guide](benchmark/README.md#cross-batch-walk-reuse) covers memory use and full-precision validation.

To time one eight-query graph step, run `make obj/propagation` and `./obj/propagation 4096 16 500`. The [Phase VIII benchmark](benchmark/README.md#sparse-propagation-kernels) compares two builds on synthetic graphs and the full Yahoo workload. [Compact node IDs](docs/library.md#choose-a-traversal) are automatic and keep the public CSR format unchanged.

To compare batch widths, SIMD and graph layouts for the same 16 queries, run `make obj/hardware` and `python3 benchmark/hardware.py --sizes 4096 --steps 64 --csv hardware.csv`. The [Phase IX study](benchmark/README.md#hardware-aware-diffusion) includes graphs up to 1,048,576 nodes and checks the complete learner against Phase VIII.

Build the separate research program with `make perdif_solvers` and run `python3 benchmark/solvers.py --reps 4 --json solvers.json` to compare training loss, scores, ranks and timings.

To reproduce the [Yahoo measurements](benchmark/README.md), run `python3 benchmark/yahoo.py --threads 10 --reps 5 --cache both --json yahoo.json` after `make`. The [full-precision comparison](benchmark/README.md#full-precision-comparison) checks every candidate score and target rank before rounding.

To run all tests with CMake and CTest (3.20 or later), use a separate build directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPERDIF_TEST_YAHOO=ON -DPERDIF_BUILD_BENCHMARKS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

For a shared library, add `-DBUILD_SHARED_LIBS=ON` to the configure command. With Make, use `BLAS_LIBS` to override the default link flags. `make clean` removes Make build products and keeps experiment outputs.

## Working on the code

The [method guide](docs/method.md) connects the paper's equations to [graph construction](src/sparse/model.c), [walks](src/diffusion/walk.c), [batched scoring](src/diffusion/batch.c) and [optimization](src/optimization/fit.c). The library contains no file handling or thread scheduling. The [command-line layer](cli/) owns those tasks. New experiments can call the public API without adopting the Yahoo input format.

When changing the mathematics, add a small case with a known answer to the C tests and run the full Yahoo regression. When changing the API or packaging, build the [downstream example](docs/library.md#link-from-another-project) against a fresh installation.

## Citation

Athanasios N. Nikolakopoulos, Dimitris Berberidis, George Karypis and Georgios B. Giannakis. [Personalized Diffusions for Top-N Recommendation](https://doi.org/10.1145/3298689.3346985). RecSys 2019, pp. 260–268.

```bibtex
@inproceedings{PERDIF:2019,
  author    = {Nikolakopoulos, Athanasios N. and Berberidis, Dimitris and Karypis, George and Giannakis, Georgios B.},
  title     = {Personalized Diffusions for Top-{N} Recommendation},
  booktitle = {Proceedings of the 13th ACM Conference on Recommender Systems},
  year      = {2019},
  pages     = {260--268},
  doi       = {10.1145/3298689.3346985}
}
```

Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos. Copyright 2019, Regents of the University of Minnesota. [Apache License 2.0](LICENSE).
