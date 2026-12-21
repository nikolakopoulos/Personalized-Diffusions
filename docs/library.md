# Using libperdif

The [public C header](../include/perdif/perdif.h) defines the API and memory ownership rules. The [four-item example](../examples/quickstart.c) is a complete program with no dataset, Python or command-line dependency.

## Install locally

Use CMake 3.18 or later and a C11 compiler. The library uses Accelerate on macOS or OpenBLAS on Linux. Install the OpenBLAS development headers and library on Linux. This build includes only the library and public header, license and CMake package files.

```sh
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release \
  -DPERDIF_BUILD_CLI=OFF -DPERDIF_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build build-lib --parallel
cmake --install build-lib --prefix "$PWD/build-lib/prefix"
```

The default is a static library. For a shared library add `-DBUILD_SHARED_LIBS=ON` when configuring. On Linux, set `PERDIF_CBLAS_INCLUDE_DIR` and `PERDIF_CBLAS_LIBRARY` to the directory containing `cblas.h` and the library file if they are outside normal search paths. A static consumer also needs the development dependency.

## Link from another project

Use the exported target to carry include paths and link requirements.

```cmake
cmake_minimum_required(VERSION 3.18)
project(MyRecommender LANGUAGES C)
find_package(PerDif 1 CONFIG REQUIRED)
add_executable(recommend main.c)
target_compile_features(recommend PRIVATE c_std_11)
target_link_libraries(recommend PRIVATE PerDif::perdif)
```

To exercise this arrangement with the [downstream test project](../tests/consumer/CMakeLists.txt), run the following from the repository root.

```sh
cmake -S tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/build-lib/prefix"
cmake --build build-consumer
./build-consumer/consumer
```

The example's graph is a four-item cycle. The first step lands on the validation target. After adding that target to the history, one of the two remaining items is reachable in a single step.

```text
Weights for lengths 0, 1, 2: 0.00 1.00 0.00
Unseen items: 2 (0.50), 3 (0.00)
```

## API contract

Use `#include <perdif/perdif.h>`. All C indices are **zero-based**. The [command-line text files](../DATA.md) use one-based input IDs. For a model with *m* nodes, *r* candidates and maximum walk length *K*, supply these buffers.

| Call | Input | Output |
| --- | --- | --- |
| `perdif_model_create` | *m + 1* CSR offsets, destination IDs and weights | An owned, immutable copy of the normalized graph |
| `perdif_walks` | History and ordered candidates | *(K + 1) × r* doubles in step-major order |
| `perdif_fit` | History, target followed by negatives, strategy and loss | *K + 1* doubles for theta and optionally *K* for mu |
| `perdif_score` | Scoring history and theta | *m* doubles in item order, including seen items |
| `perdif_evaluate` | Candidate scores with the target first, cutoff | One `perdif_metrics` with the contributions for this user |
| `perdif_model_free` | A model or `NULL` | Releases all storage owned by the model |

Keep a model alive until all calls using it have returned and all its tiles have been freed. The library holds no references to the input arrays after construction. Parallel callers may use the same model with their own output buffers. Each scalar call allocates its own scratch space. Check returned status values before using outputs. `perdif_strerror` returns a static diagnostic string. Error paths return control to the caller without writing files or terminating the host process.

Use distinct item IDs for a nonempty history. For fitting, none of the candidates can have appeared in that history. For scoring, theta must contain finite nonnegative entries with a sum within `1e-8` of one. Filter seen IDs before sorting the unseen scores. To compute a held-out metric, gather scores in candidate order before calling `perdif_evaluate`.

## Batch queries

The batch API is available from version 1.1. Create one `perdif_workspace` per concurrent caller. It works with any model of the configured node count and any positive number of requests. The maximum length *K* is fixed for its lifetime. Each `perdif_query` borrows a history and an ordered candidate list until the call returns. History lengths may differ. Candidate counts must agree within a call, and can change between calls.

For *n* queries with *r* candidates, allocate contiguous arrays of doubles. Query *j* starts at *j* times the indicated row size.

| Call | Row size | Within one query |
| --- | ---: | --- |
| `perdif_walks_batch` | *(K + 1) × r* | Step first, then candidate. Require *r* ≥ 1. |
| `perdif_fit_batch` | *K + 1* for theta and *K* for optional mu | Target first, at least one negative, *K* ≥ 1. Repeated negatives retain their multiplicity. |
| `perdif_score_batch` | *r* or *m* | Scores in candidate order. Use `{NULL, 0}` for every candidate list to score all *m* nodes in node order. |

For example, given `model`, `k`, `n`, two arrays of queries and the output buffers, a caller can fit on the original histories and then score on histories that include the validation interaction.

```c
perdif_workspace *work = NULL;
perdif_status status = perdif_workspace_create(&work, perdif_model_size(model), k);
if (status == PERDIF_OK)
    status = perdif_fit_batch(model, work, train, n, PERDIF_DICTIONARY,
                              PERDIF_RMSE, theta, NULL);
if (status == PERDIF_OK)
    status = perdif_score_batch(model, work, test, n, theta, scores);
perdif_workspace_free(work);
```

Keep the same user order in `train` and `test`. Reuse the workspace for further calls before freeing it. This constructor processes up to eight queries at a time. Training storage is created on demand and reused while the candidate count, strategy and loss stay the same. Share model data freely. Keep workspaces and outputs private to each caller. On any error discard the outputs of that call. The workspace remains reusable.

### Configure batched propagation

Version 1.7 adds `perdif_workspace_create_ex`. Use `find_package(PerDif 1.7 CONFIG REQUIRED)` for installed builds. Replace the workspace creation in the example above with the following to use adaptive widths, automatic push and portable pull.

```c
perdif_workspace *work = NULL;
perdif_status status = perdif_workspace_create_ex(
    &work, perdif_model_size(model), k, 0,
    PERDIF_KERNEL_AUTO, PERDIF_KERNEL_PORTABLE);
```

Choose a fixed capacity *c* of 1, 4, 8 or 16, or pass zero. With zero, the [adaptive policy](method.md#12-select-a-width-and-kernel) sets *c* to 8 or 16 and narrows partially occupied groups. A single query always uses scalar push. The original constructor selects eight and `PERDIF_KERNEL_AUTO` for both directions. The two walk states together reserve *2 × c × m* doubles per workspace. Fitting adds *c × (K + 1) × r* doubles for training probabilities plus one reusable optimizer.

| Policy | Eight-lane propagation |
| --- | --- |
| `PERDIF_KERNEL_PORTABLE` | C loops, including any vectorization by the compiler. |
| `PERDIF_KERNEL_NATIVE` | Select the best available explicit kernel for this CPU, with portable fallback. |
| `PERDIF_KERNEL_AUTO` | Use NEON on large, sparsely active pushes. Use portable C elsewhere, including pull. |

The policies are independent of the [traversal](#choose-a-traversal) on the model. Widths 1, 4 and 16 use portable C. `perdif_sparse_backend()` returns a static string indicating what `NATIVE` can use (`neon`, `avx2`, `avx512` or `portable`). The NEON kernel uses fused multiply-add. Rounding can differ across CPUs and compiler flags. To disable explicit intrinsics for both propagation and projection, configure CMake with `-DPERDIF_DISABLE_SIMD=ON` or run `make clean` then `make PERDIF_DISABLE_SIMD=1`.

### Fit and score paired queries

Version 1.5 adds `perdif_fit_score_batch`. Use `find_package(PerDif 1.5 CONFIG REQUIRED)` when linking against the installed library. For the same model and user order, the following call replaces the two batch calls above. Use a live workspace and allocate `n` records of type `perdif_reuse_status` for `reuse`, or pass `NULL` to omit them.

```c
status = perdif_fit_score_batch(model, work, train, test, n,
                                 PERDIF_DICTIONARY, PERDIF_RMSE, theta, NULL,
                                 scores, PERDIF_SOLVER_PROJECTED, PERDIF_PROJECTION_AUTO,
                                 NULL, NULL, reuse);
```

The fitting inputs, outputs and optional diagnostic records follow `perdif_fit_batch_with_solver`. Each test list starts with its target and has the same positive length *s*, independent of the training candidate count. Provide *n × s* scores. Repeated and previously seen test IDs are valid. Use separate calls for a full catalog.

| Per-user status | Test scoring |
| --- | --- |
| `PERDIF_REUSE_APPLIED` | The test history contains all training items plus the validation target. The scorer combines the training walk and a walk from that item. |
| `PERDIF_REUSE_HISTORY` | The history is valid but differs from that update. The scorer starts from the complete test history. |
| `PERDIF_REUSE_TIE` | A distinct candidate is within `2e-12` of the target. The scorer returns fresh scores for the row. |

An invalid history still fails the call. The [derivation](method.md#10-reuse-training-walks) explains the roundoff safeguard. The paired workspace allocates an extra *c × (K + 1) × s* doubles on demand. It retains capacity for the current test width and never reuses probabilities across calls. Query order is preserved. Grouping users with the same validation target in blocks of capacity *c* lets the library diffuse that item just once per eligible block. The CLI groups by eight with `-reuse_walks`, so a 16-lane block may span two groups.

### Share a tile across calls

Version 1.6 adds `perdif_walk_tile_create` and `perdif_fit_score_tiled`. A tile contains the responses of one immutable model to a set of validation targets. Choose a nonempty list of distinct node IDs. Each eligible user in the calls below must have their validation target in that list. The test target can be any node. Incompatible histories take the ordinary scoring path even if their validation target is absent from the tile.

```c
perdif_walk_tile *tile = NULL;
perdif_items seeds = {validation_ids, distinct_count};
status = perdif_walk_tile_create(&tile, model, work, seeds);
if (status == PERDIF_OK)
    status = perdif_fit_score_tiled(tile, work, train, test, n,
                                    PERDIF_DICTIONARY, PERDIF_RMSE, theta, NULL,
                                    scores, PERDIF_SOLVER_PROJECTED,
                                    PERDIF_PROJECTION_AUTO, NULL, NULL, reuse);
/* Additional batches can use the same tile here. */
perdif_walk_tile_free(tile);
```

The tile copies the IDs. Keep the model alive until the last tile is freed. The creation workspace can be reused or freed immediately. Other workspaces must match its node count and *K* ≥ 1. Concurrent callers can share a tile with private workspaces and output buffers. Wait until all callers finish before freeing the tile.

Each of the *b* seeds costs *K × n_nodes* doubles plus one ID. Step zero is implicit. Split large sets into disjoint tiles and free each after its last use to bound memory. The API accepts any positive tile width up to the node count. The [CLI scheduler](../DATA.md#share-item-walks-across-batches) performs grouping and restores output order automatically.

### Choose a traversal

With version 1.4 or later, use `find_package(PerDif 1.4 CONFIG REQUIRED)` to call the extended constructor. It accepts the same outgoing CSR arrays and an additional `perdif_traversal` argument.

```c
perdif_model *model = NULL;
perdif_status status = perdif_model_create_ex(&model, n, nnz, offsets, columns, weights,
                                               PERDIF_TRAVERSAL_AUTO);
```

| Policy | Work per batched step | When to try it |
| --- | --- | --- |
| `PERDIF_TRAVERSAL_PUSH` | Scan source rows and scatter only from active rows | Short walks, sparse reachability or limited memory. Also the behavior of `perdif_model_create`. |
| `PERDIF_TRAVERSAL_PULL` | Gather incoming contributions once per destination | Compare dense walks with push on a particular graph. |
| `PERDIF_TRAVERSAL_AUTO` | Estimate active edge coverage and choose a direction at every step | Repeated batches on graphs where walks spread quickly. |

Supply 64-bit CSR offsets and node IDs as usual. The model copies each edge's endpoint into the smallest supported width that fits all *n* nodes. Both orientations use the same width. A bipartite model chooses its own width after including the users.

| Nodes | Bytes per ID (*b*) | Bytes per edge including its double weight |
| ---: | ---: | ---: |
| 1 to 65,536 | 2 | 10 |
| 65,537 to 4,294,967,296 | 4 | 12 |
| More than 4,294,967,296 | 8 | 16 |

For nonempty graphs, pull and auto build one immutable incoming index shared by all workers. Its arrays add `8 × (n + 1) + (8 + b) × nnz` bytes with eight-byte doubles, plus fixed bookkeeping. Offsets always use 64 bits. The model frees the index on destruction. Construction returns `PERDIF_OUT_OF_MEMORY` if allocation fails. Scalar calls, one-query tails and models returned by `perdif_model_bipartite` use push. See the [method](method.md#6-share-work-across-users) and [measurements](../benchmark/README.md#sparse-propagation-kernels).

### Fitting diagnostics and projection options

Version 1.2 adds `perdif_fit_batch_ex`. It takes two more arguments after `mu`, a `perdif_projection` policy and an optional caller-owned array of *n* `perdif_diagnostics` records. The following call fills `diagnostics[j]` for `train[j]` using the same workspace and arrays as above.

```c
status = perdif_fit_batch_ex(model, work, train, n, PERDIF_DICTIONARY,
                             PERDIF_RMSE, theta, NULL,
                             PERDIF_PROJECTION_AUTO, diagnostics);
```

Call this in place of `perdif_fit_batch` while the workspace is alive. The ordinary function uses `PERDIF_PROJECTION_AUTO` and a null diagnostics pointer. Check the status before reading any records. A fit ending at the iteration limit returns its final coefficients and `PERDIF_OK`. Consult `reason` to distinguish that case from a tolerance stop.

| Policy | Behavior |
| --- | --- |
| `PERDIF_PROJECTION_BASELINE` | Repeat the full threshold search. This also describes the scalar API. |
| `PERDIF_PROJECTION_REUSE` | Verify a proposed active set with portable C. |
| `PERDIF_PROJECTION_AUTO` | Verify the same proposal with the compiled SIMD backend when available. |

Only 15- and 30-coordinate projections can reuse a mask. The first projection of every fit runs the full search. No mask crosses users or calls. `perdif_projection_backend()` returns a static string identifying the compiled automatic backend. Configure CMake with `-DPERDIF_DISABLE_SIMD=ON` or run `make clean` then `make PERDIF_DISABLE_SIMD=1` to disable explicit intrinsics.

The [diagnostic fields](../DATA.md#fit-diagnostics) have the same meanings in C and in the TSV files. The [derivation](method.md#7-verify-projections-and-check-optimality) explains the simplex gap, its feasibility assumption and the special case of a discrete single-best fit.

## Choose a solver

Version 1.3 adds `perdif_fit_batch_with_solver`. For a CMake consumer that calls it, use `find_package(PerDif 1.3 CONFIG REQUIRED)`. Select `PERDIF_SOLVER_HULL` for Dictionary, PPR or HK with either loss. The existing scalar and batch entry points keep their behavior. Use a batch of one for a single hull fit. The new call accepts the same queries, workspace and output shapes as `perdif_fit_batch_ex`. You can switch solvers on a workspace between calls.

```c
/* Replace the fit call in the batch example. Supply n records in each
   optional array, or pass NULL for either array independently. */
size_t restarts = 0;
status = perdif_fit_batch_with_solver(
    model, work, train, n, PERDIF_DICTIONARY, PERDIF_RMSE, theta, NULL,
    PERDIF_SOLVER_HULL, PERDIF_PROJECTION_AUTO, diagnostics, info);
if (status == PERDIF_OK) {
    for (size_t i = 0; i < n; ++i)
        if (info[i].used == PERDIF_SOLVER_PROJECTED)
            ++restarts;
}
```

Here `info` points to *n* caller-owned `perdif_solver_info` records and `diagnostics` points to *n* `perdif_diagnostics` records. Omit the loop when passing a null `info` pointer. Check the status before reading any outputs.

| Requested solver | Returned fit |
| --- | --- |
| `PERDIF_SOLVER_PROJECTED` | Same behavior as `perdif_fit_batch_ex` with the selected projection. No hull transfers. |
| `PERDIF_SOLVER_HULL` | A feasible mixture with an estimated absolute gap at most `1e-12`, or a fresh projected-gradient fit using the supplied projection policy. Free and single-best return `PERDIF_INVALID_ARGUMENT`. |

The [hull algorithm](method.md#9-fit-the-hull-in-production) permits exact zeros and can change test ranks. For a successful hull fit the reason is `PERDIF_STOP_GAP` or `PERDIF_STOP_ZERO_CURVATURE`. Iterations count transfers and `max_change` is the last transfer amount. No projections are reused. On fallback the ordinary diagnostic record describes only projected gradient. The separate `info[i].transfers` retains the number of completed transfers before restarting. A fallback can have a gap above the hull tolerance. Neither output array influences the numerical decisions.

## Optional joint user–item walk

`perdif_model_bipartite` builds a separate graph from an existing item model, one history per user and a crossing probability. It places the *n* users before the *m* items. Start a walk from the singleton user ID and add *n* to each item ID when gathering candidates. The item scores occupy indices *n* through *n + m − 1*. Isolated nodes keep the mass that would have crossed. Free both models independently.

The Yahoo commands use only the item graph. The [joint-graph unit test](../tests/unit/api.c) verifies probability conservation on both types of nodes.
