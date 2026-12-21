# Verifying PerDif

From the repository root, run `make -j2 test` for the unit and integration tests, then `make test-yahoo` for the original data and ranking results. These use Python 3.8+ with the standard library and the [normal build dependencies](../README.md#quick-start). The [technical report](../output/pdf/perdif-optimizations.pdf#page=29) explains the checks and their limits.

## Measure production coverage

Use CMake and CTest 3.20 or later and a matching set of `clang`, `llvm-profdata` and `llvm-cov`. On macOS the driver can locate LLVM tools with `xcrun`. On Linux put the binaries from one LLVM installation first on `PATH`. Use a single-configuration CMake generator such as Unix Makefiles or Ninja.

```sh
make coverage
# Equivalently, choose a results directory
python3 tests/measure_coverage.py --output build-coverage
```

The [driver](measure_coverage.py) creates a fresh Release build with shared libraries, native kernels and Clang source instrumentation. Atomic counter updates prevent lost increments across threads. They slow down the measurement, so use a normal build for timings.

The driver limits BLAS to one thread, runs the complete CTest suite with Yahoo and the comparison tools, checks a synthetic workload and moves an installation before running the installed command and two downstream tests. Each process and instrumented image writes its own profile. Compiler probes run outside the measured set.

Open `build-coverage/html/index.html` for line counts and branch outcomes. The same directory tree includes `summary.md`, `coverage.svg` and `coverage.json`. The JSON records the compiler, OS family, architecture, source fingerprint and **[covered, total]** counts for each file and group. The fingerprint covers build definitions and source files, including tests and benchmark drivers. The Yahoo regression verifies the dataset separately.

Only mapped production code under `src/` and `cli/` contributes to the percentages, including internal headers and production sources compiled into private tests. A test or benchmark can exercise production code without its own driver counting toward the totals. Uncompiled architecture guards contribute no branches. LLVM counts true and false outcomes for individual conditions, including short-circuit conditions. Compiler versions, CPU targets and thread schedules can change these counts.

### Gates and snapshots

The driver checks the library, commands and combined totals separately against **95% lines, 90% branches and 100% functions**. It also checks for missing production C files and invalid counts. The additional baseline check permits a drop of at most **0.50 percentage points** in each metric per group. Both checks use counts before rounding. On macOS arm64, reproduce the CI comparison with

```sh
python3 tests/measure_coverage.py --baseline benchmark/results/coverage-m4.json
```

On another platform, run once with `--output build-reference` on the reference version and use `--baseline build-reference/coverage.json` on the proposed version. Use the same compiler and build settings. The driver rejects a different OS family or architecture. Investigate changes in per-file coverage and mapped lines before updating a baseline.

The README badge shows the [recorded M4 run](../benchmark/results/coverage-m4.json). [GitHub Actions](../.github/workflows/test.yml) publishes the current table in its job summary and the full report in the `production-coverage` artifact. To refresh the recorded files after review, copy `build-coverage/coverage.json` and `build-coverage/coverage.svg` to `benchmark/results/coverage-m4.json` and `benchmark/results/coverage-m4.svg`.

To reproduce the [Phase IX measurement](../benchmark/results/coverage-ix-m4.json) from a checkout with Git history, run the current driver against the earlier tree. That version is expected to exit unsuccessfully **after** writing its report because several measurements fall below the new floors.

```sh
prior=$(mktemp -d)
git archive 75b5c39 | tar -x -C "$prior"
# Keep the old test's internal LLVM names distinct from src/diffusion/simd.c
mv "$prior/tests/unit/simd.c" "$prior/tests/unit/simd_test.c"
python3 - "$prior/CMakeLists.txt" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_text(p.read_text().replace("tests/unit/simd.c", "tests/unit/simd_test.c"))
PY
cp tests/measure_coverage.py "$prior/tests/"
python3 "$prior/tests/measure_coverage.py" --output build-coverage-ix
```

## Check the mathematics

[Seeded tests](unit/properties.c) construct 32 directed graphs with seeds 2019 through 2050. Each graph gets an independent dense transition matrix, 17–32 users and walks of length zero through a maximum of seven steps. They include duplicate edges, zero weights, self-loops, sinks, isolated nodes and repeated candidates.

- Across push, pull and automatic traversal, test widths 1, 4, 8, 16 and automatic. Compare every landing probability, total mass, full-catalog score and ordered candidate score with the dense calculation. All 11,760 query executions use an absolute tolerance of `1e-12`.
- For each positive maximum length, compare the two Dictionary solvers under both losses. Check feasibility and reconstruct each objective from scores. For 448 pairs of fits, the two reported optimality bounds must contain the observed objective difference. The test allows nonunique coefficients.
- On failure the test prints the seed, traversal, width, user and failed expression. Rebuild and run `make obj/properties_test && ./obj/properties_test` to replay the sequence.

## Recover from failures and share data safely

The [fault harness](faults/runner.c) recompiles production sources with [private test wrappers](faults/inject.h). They stay out of the installed library and executables. A clean run counts allocations. The test fails each allocation in turn, retries the same operation with surviving objects, compares weights and scores and checks that live allocations return to zero. The M4 run exercised 41 such failures. Separate checks interrupt stream creation, each of three cache writes and reads, and creation of a checksum worker. They verify preservation of the prior cache, cleanup, read misses and serial fallback.

The [concurrency test](unit/concurrency.c) synchronizes five threads sharing a read-only model and walk tile, each with its own workspace. Every thread checks 24 rounds of 19 users against known scores, including tie replay. Run ThreadSanitizer separately from AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DPERDIF_BUILD_BENCHMARKS=ON \
  -DCMAKE_C_COMPILER=clang -DCMAKE_C_FLAGS="-O1 -g -fsanitize=thread -fno-omit-frame-pointer"
cmake --build build-tsan --parallel 3
TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan --output-on-failure \
  -R '^(public_api|faults|cache|concurrency|dispatch_policy|properties|indices|simd|partition|hardware|dispatch|propagation|kernels|reuse|cli)$'
TSAN_OPTIONS=halt_on_error=1 ./build-tsan/perdif_learn -reuse_tiles=8 -usr_threads=10 \
  -batch_width=auto -push_kernel=native -pull_kernel=native -strategy=dictionary \
  -solver=hull -max_walk=3 -traversal=auto -input_threads=4 -cache_inputs \
  -cache_dir=build-tsan/cache -profile -output_dir=build-tsan/yahoo
```

## Verify kernel selection and arithmetic

[Dispatch tests](unit/dispatch.c) record calls at the SIMD boundary so that selecting the wrong path fails even when two kernels agree numerically. [Kernel tests](unit/simd_test.c) check both directions against scalar scatter with three ID widths, unaligned buffers, guard values, signed zero and ten patterns of active lanes.

```sh
make obj/simd_test
./obj/simd_test                 # every available native backend
./obj/simd_test neon            # require NEON on arm64
./obj/simd_test avx2            # require AVX2 on x86-64
./obj/simd_test avx2 avx512     # require both on a capable host
```

Only run requirements supported by the host. A requested backend that did not execute is an error. Use a separate CMake build with `-DPERDIF_DISABLE_SIMD=ON` for the portable path. The CI matrix requires native NEON and AVX2 on the corresponding shared builds, and AVX-512F when the Linux CPU advertises it.

The optional software test compiles the same x86 kernels with native intrinsics disabled. It needs the pinned SIMDe headers only for this test. It cannot validate CPU feature detection, native instruction generation or performance.

```sh
git clone https://github.com/simd-everywhere/simde.git build-simde
git -C build-simde checkout 71fd833d9666141edcd1d3c109a80e228303d8d7
clang -std=c11 -O2 -Iinclude -Isrc -isystem build-simde -DPD_TEST_SIMDE \
  tests/unit/simd_test.c -lm -o build-simde/test_simde
./build-simde/test_simde
```

## Measure sensitivity to deliberate defects

Run `make mutations` or save a detailed record with

```sh
python3 tests/mutations.py --json build-mutations.json
```

The [mutation driver](mutations.py) uses temporary copies, builds each unmodified test first, changes one expression at a time and forces a rebuild. Detection requires the assigned test to fail at the expected assertion or dense-reference check. A survivor fails the study. A missing edit site, build failure, timeout, unexpected assertion or crash invalidates the run. The [recorded results](../benchmark/results/mutations-m4.json) cover 13 selected defects. Review the list when changing dispatch policy, arithmetic or stopping criteria.
