# Datasets and experiment outputs

The command-line programs read plain text files. If you already have the histories and item model in memory, see the [C interface](include/perdif/perdif.h) and [standalone example](examples/quickstart.c). **Input files use one-based IDs. The C API and per-user outputs use zero-based IDs.**

## Run separate experiments

From the repository root, build the commands with `make` and try two strategies on the same input. Each run gets its own folder so you can compare scores and weights afterwards.

```sh
./perdif_learn -input_dir=data/in/yahoo -output_dir=data/out/free-k3 -strategy=free -max_walk=3
./perdif_learn -input_dir=data/in/yahoo -output_dir=data/out/dictionary-k3 -strategy=dictionary -max_walk=3
```

Both commands also accept `-dataset=NAME` (default `yahoo`). This shorthand reads `data/in/NAME/` and writes `data/out/NAME/`. The `-input_dir` and `-output_dir` flags override those paths independently, in any argument order. Each override points directly to a dataset or run directory. Relative paths start at the current working directory.

## Reuse candidate lists

For repeated runs on the same split, add `-cache_dir=data/out/yahoo-cache` to both commands above. Use a separate writable cache directory per dataset. Omit the flag to parse the text files directly without creating cache files.

The first run parses the candidate text and writes `CV.csr.pdc` and `TestSet.csr.pdc`. Model selection uses only the first file. Each file stores one list of zero-based IDs per user with the target first and repeated negatives in their original positions. The cache uses 32-bit IDs for catalogs of up to 4,294,967,295 items and 64-bit IDs otherwise. The two Yahoo files together occupy about 56 MiB on disk.

Every run still reads the original text to check its contents. A cache hit skips integer parsing and transposition. The reader checks the file version, dimensions, size, checksums and item bounds. Both paths validate candidates against the current histories. Missing or invalid source data fails the run. The CLI rebuilds stale or damaged cache files from the text and reports hits and writes on standard error.

Use a trusted local directory. The native-endian format uses noncryptographic checksums (MurmurHash64A) to detect accidental changes. Concurrent commands can share the cache because each writer publishes a complete temporary file by atomic rename. Keep experiment outputs separate. You can delete the cache between runs.

### Cache models and histories

Add `-cache_inputs` alongside `-cache_dir=PATH` to cache the parsed sparse matrices too. The learner writes `R.csr.pdc`, `R_full.csr.pdc` and one file under `selected/` per model. Model selection reuses `R.csr.pdc` and stores models under `validation/`. Each model cache filename appends `.pdc` to the original name. This layout keeps equal model names from different stages separate.

The matrices preserve row offsets and item IDs in source order. Model entries also retain the raw double weights. A hit skips parsing, then runs the usual normalization, item bounds, duplicate-history and split checks. Changing the traversal or solver can reuse every entry. The incoming graph index is built in memory only. The full Yahoo learner cache occupies about 63.6 MiB. Use a writable directory outside the input model directories and keep the original text available.

### Load candidates in parallel

`-input_threads=N` sets a positive limit for the input stage, including the calling thread. The default is one. Both commands finish loading before starting their compute workers. Changing `-input_threads` leaves `-usr_threads` and `-num_threads` unchanged.

| Budget | Learner | Model selection |
| ---: | --- | --- |
| 1 | Read validation and test in sequence | Read validation |
| 2 | Load and validate the two splits concurrently | Overlap validation source and payload checks |
| 3 | Also overlap the validation source and payload checks | Same as 2 |
| 4 or more | Overlap the source and payload checks on both splits | Same as 2 |

The extra checksum workers need a candidate cache entry with plausible dimensions, an exact file length and a regular source file large enough for the declared pairs. They check the complete original bytes while the corresponding split reader verifies and decodes the binary rows. A stale source discards the decoded rows. A damaged payload also triggers a fresh parse. With no cache or on a first run, the learner can still parse both text files concurrently. If the OS declines a helper thread, the caller completes its work and prints a warning.

Each split has its own history marks. After joining all input threads, the learner reports candidate errors in validation-then-test order. It publishes candidate and history caches only after both splits pass. The model cache is independent. Parallel validation uses one extra array of `size_t` marks per additional split reader, with one entry per item.

### Choose batch width and kernels

Both commands accept these options in batch mode. Omit them with `-reference`.

| Option | Default | Effect |
| --- | --- | --- |
| `-batch_width=1\|4\|8\|16\|auto` | `8` | Number of queries propagated together. With `auto` the workspace chooses a capacity from graph size and cache, then narrows each partial group. |
| `-push_kernel=auto\|portable\|native` | `auto` | Choose how to scatter contributions from active rows. |
| `-pull_kernel=auto\|portable\|native` | `auto` | Choose how to gather incoming contributions. Requires `-traversal=pull` or `auto` for pull to run. |

The [kernel policies](docs/library.md#configure-batched-propagation) apply to eight-lane steps. Width one keeps the batch fitting code and uses scalar push. To reproduce the portable eight-lane path, set `-batch_width=8 -push_kernel=portable -pull_kernel=portable`. A larger width uses more state per worker. Tile size limits stored seed responses independently of batch width.

## Inputs

| Path | Contents | Used by |
| --- | --- | --- |
| `data/in/yahoo/R.csr` | Training histories, excluding validation and test targets | Both |
| `data/in/yahoo/CV.csr` | Validation targets and negatives | Both |
| `data/in/yahoo/CV_item_models/` | Candidate item models | `perdif_mselect` |
| `data/in/yahoo/selected_item_models/` | Item models on which to learn personalized weights | `perdif_learn` |
| `data/in/yahoo/R_full.csr` | Histories including validation interactions, excluding test targets | `perdif_learn` |
| `data/in/yahoo/TestSet.csr` | Test targets and negatives | `perdif_learn` |

For older datasets, move `TestSet.csr` from `data/out/NAME/` into `data/in/NAME/`. If the input copy is missing, `perdif_learn -dataset=NAME` can still read the old location and prints a warning. An explicit `-input_dir` disables that fallback.

These are text files without headers. Each row contains whitespace-separated pairs. Keep item and user IDs consistent across all files. The meaning of each pair depends on the file.

### User histories

One row per user in ID order. Each pair is an item ID followed by a weight. PerDif treats every listed item as an interaction and ignores its weight. Use `1` for implicit feedback, omit missing interactions, and list each item only once. Each user needs at least one interaction.

```text
1 1 3 1
2 1
```

User 1 has seen items 1 and 3. User 2 has seen item 2.

### Reuse training walks

By default, `perdif_learn` starts a separate walk on `R_full.csr`. Add `-reuse_walks` to use the [paired algorithm](docs/method.md#10-reuse-training-walks) for a one-item update. The user must have exactly the items in `R.csr` plus their first candidate in `CV.csr`. Their order can change. Other valid histories use ordinary test scoring. This option requires batched learning and works with both solvers. Model selection and `-reference` do not accept it.

The command groups users by validation target for computation and writes all outputs in the original order. It records `reuse_walks=1` in `learn.tsv` when enabled. Roundoff can affect the last digits of scores. To reproduce the original arithmetic, omit the flag.

### Share item walks across batches

Use `-reuse_tiles=N` to compute each distinct eligible validation item's walk once per model. This uses the same history check, tie safeguard and output order as `-reuse_walks`. Choose one flag per run. The default remains fresh scoring.

```sh
./perdif_learn -strategy=dictionary -max_walk=3 -solver=hull -reuse_tiles=8 \
  -usr_threads=4 -traversal=auto -profile -output_dir=data/out/tiles
```

The positive integer `N` limits the number of distinct items in one tile. A tile holds up to `N × K × n_items` doubles in addition to the paired workspace. Eight items at three steps on Yahoo take 621 KiB. The learner may choose smaller tiles to keep workers busy. Users with a popular target can share a read-only tile across workers. Choose a smaller limit if the catalog or walk length makes storage expensive. See the [scheduling algorithm](docs/method.md#11-share-item-walks-across-batches) and the [measurements](benchmark/README.md#cross-batch-walk-reuse).

The learner records `reuse_walks=1` and `reuse_tiles=N` in `learn.tsv` for this mode. Both reuse options require batched learning. They work with either solver.

### Validation and test candidates

Each pair is a **user ID followed by an item ID**. Every row lists all users in ascending order. The first row contains one target per user. Each subsequent row supplies one negative per user. Include at least one negative and never reuse the target as a negative. Keep candidates outside the corresponding history (`R.csr` for validation, `R_full.csr` for testing).

```text
1 2 2 3
1 4 2 1
1 5 2 4
```

User 1's target is item 2, competing against items 4 and 5. User 2's target is item 3, competing against items 1 and 4. Repeated negatives count multiple times.

### Item models

Use one file per model with `.model` anywhere in its name. PerDif reads nonhidden matching files in lexicographic order. All models in a directory must have the same number of items.

Row *i* contains pairs of destination item ID and nonnegative weight for outgoing edges from item *i*. Include a line for every item. Use a blank line for an item with no outgoing edges. For example, `2 0.75 4 0.25` on the first line gives item 1 edges to items 2 and 4.

Supply the unnormalized weights. PerDif divides by the largest row sum and assigns the remaining mass to self-loops. Build these models from the training data, keeping the held-out targets out of the model.

For a complete six-item example with expected predictions, see [the command-line tests](tests/integration/test_cli.py).

## Outputs

Both programs create their output directory and its subdirectories as needed. Each completed run writes a two-column metadata file, `learn.tsv` or `mselect.tsv`. It records the input path, dimensions, candidate counts, maximum walk length, evaluation cutoff, worker count, score-saving option and model order. The learner also records the test path, strategy and loss. Paths and names escape backslashes, tabs and line breaks as `\\`, `\t`, `\r` and `\n`.

The `kernels` entry is `batch` by default or `reference` when `-reference` selects the scalar implementation. Runs with `-cache_dir` record the cache path as `cache_dir`. Enabling `-cache_inputs` adds `cache_inputs=1`. An explicit `-traversal=push|pull|auto` adds `traversal` and requires batch mode. The default is push. An explicit `-input_threads=N` records the requested budget as `input_threads`.

Explicit batch or kernel options add the corresponding `batch_width`, `push_kernel` or `pull_kernel` entries plus `sparse_backend`. The latter reports the best available native kernel (`neon`, `avx2`, `avx512` or the `portable` fallback). The actual kernel can vary across steps.

Use `-profile` with either command to print timing details on standard output. Profiling leaves output files unchanged.

| Fields | Meaning |
| --- | --- |
| `model`, `history`, `candidates` | Elapsed seconds for model loading and indexing, histories, and the entire candidate stage including validation. |
| `source`, `payload`, `validation` | Total seconds spent checking candidate source files, verifying and decoding cache payloads, and checking splits. The first two exclude text parsing and cache writes. These timings can overlap. |
| `split_workers`, `checksum_workers` | Split readers including the caller, and auxiliary source checks actually launched. These are counts. |
| `fit`, `score`, `evaluate` | Summed worker seconds for training walks and optimization, scoring, and ranking including any score copies. For model selection `fit` is zero and `score` covers validation walks. |

With either walk reuse option, `fit` includes combined fitting and scoring and `score` is zero. The additional `Reuse` line counts user–model pairs. `applied` counts scores returned by reuse, `history` counts incompatible updates scored from scratch and `tie` counts possible target ties scored again using the full history. The three counts sum to the number of users times the number of models.

With `-reuse_tiles=N`, `fit` also includes tile preparation and waiting for shared tiles. The `Tiles` line gives the total tiles built (`count`), number of single-item trajectories computed (`walks`) and maximum response bytes in a single tile (`peak_bytes`). The first two sum across models. A tile shared by several workers counts once. Users with incompatible histories require no tile. The memory field excludes the model, user ordering, workspaces, IDs and other live tiles.

Use the ordinary input and compute time lines for elapsed times. Summing the per-worker measurements can double-count concurrent work.

In the following table, `<model>` is the entire input model filename. Parameter and score matrices contain one row per user in input order, without a header.

| File | Contents |
| --- | --- |
| `model_parameters/<model>.theta` | Diffusion weights for lengths 0 through *K*, in ascending order. |
| `model_parameters/<model>.mu` | The *K* continuation probabilities in the walk's time order. An unreachable step has probability zero by convention. |
| `model_parameters/<model>.diagnostics.tsv` | With `perdif_learn -diagnostics`, one row per fit with a header. See [Fit diagnostics](#fit-diagnostics). |
| `model_parameters/<model>.trend` | Validation HR, ARHR and NDCG by step. The first numeric row is a zero placeholder for step 0. Model selection considers steps 1 through *K*. |
| `predictions/<model>.results` | Test metrics for each **zero-based** user index, followed by the mean. |
| `predictions/w0.pred` | With `perdif_learn -save_vals`, the test target score followed by negative scores in candidate file order. |
| `val_workspace/w0_step_6.pred` | With `perdif_mselect -save_vals`, validation scores at step 6. Set `-max_walk=6` or higher. |

The `w0`, `w1`, … prefixes index the sorted model filenames, starting at zero. Each run replaces files with matching names. Use a fresh `-output_dir` for every configuration you want to keep.

### Choose a solver

The batched learner defaults to projected gradient. For `dictionary`, `ppr` and `hk`, use `-solver=hull` to fit a convex mixture of profiles by transferring weight between them. Both the default squared loss and `-bpr_fit` support this option. The solver can change test scores and ranks, so keep the output directories separate.

```sh
./perdif_learn -strategy=dictionary -max_walk=3 -solver=projected -diagnostics -output_dir=data/out/projected
./perdif_learn -strategy=dictionary -max_walk=3 -solver=hull -diagnostics -output_dir=data/out/hull
```

An explicit `-solver` adds the requested solver to `learn.tsv` under the key `solver`. Omit the flag to preserve the previous metadata format. The flag is unavailable with `-reference` and `perdif_mselect`.

A hull fit must pass the feasibility and absolute gap checks at 10⁻¹². If the checks fail, progress stalls or 4,096 transfers leave the fit unresolved, the learner restarts projected gradient from uniform weights for that user. With `-solver=hull`, `-projection` selects the policy for these retries. Use the per-user diagnostics below to identify them.

### Fit diagnostics

To inspect convergence on the validation candidates, run

```sh
./perdif_learn -strategy=dictionary -projection=auto -diagnostics -output_dir=data/out/diagnostics
```

The learner records `projection`, `projection_backend` and `diagnostics` (`0` or `1`) in `learn.tsv`. Both flags require batched fitting. The scalar `-reference` path always reports `baseline` and `portable`.

| Projection policy | How it computes a simplex projection |
| --- | --- |
| `baseline` | Find the active coordinates from scratch on every iteration. |
| `reuse` | Try the previous iteration's active set for this user. Check that it still selects exactly the same coordinates and fall back to the baseline if it fails. |
| `auto` (default) | Use the same check with the compiled backend (`neon`, `sse2` or `portable`). |

Reuse and SIMD apply to 15- and 30-coordinate simplexes. Other sizes use the baseline. The backend entry identifies the compiled implementation for the policy, even when the fit skips projection.

With `-diagnostics`, each model gets the following columns. Computing them leaves the stopping rule unchanged.

| Column | Meaning |
| --- | --- |
| `user` | Zero-based user index matching the test results. |
| `iterations` | Number of steps taken by the solver that returned the fit. A hull step transfers weight between profiles. |
| `projections_reused` | Projected steps that accepted the previous active set. Always zero for hull solutions. |
| `reason` | `tolerance` for a maximum coordinate change at most 10⁻⁶, `limit` for 10,000 steps without reaching tolerance, `zero-curvature` for a zero squared Gram norm, `single-best` for exhaustive walk-length selection, or `gap` for a certified hull solution. |
| `max_change` | Largest absolute coordinate change in the final step, or zero if no steps ran. |
| `objective` | Full sum of squared residuals for the selected fitting loss. |
| `dual_gap` | Upper bound on the remaining objective improvement for a feasible simplex point *x*, computed as *x*ᵀ*g* − min(*g*) with gradient *g*. |
| `feasibility` | Larger of the absolute deviation of the weight sum from 1 and the largest violation of nonnegativity. |

With `-solver=hull -diagnostics`, each row has two additional columns.

| Column | Meaning |
| --- | --- |
| `solver` | `hull` for a successful hull fit or `projected` for a fallback. |
| `transfers` | Completed hull transfers, including those before a restart. For a fallback, `iterations` counts only the projected steps. |

A `gap` row can have zero transfers when the best individual profile already passes the checks. If all candidates are unreachable, the learner keeps the uniform profile mixture and reports `zero-curvature`.

For `free`, *x* contains walk-length weights. For `ppr`, `hk` and `dictionary`, it contains profile mixture weights. For `single-best`, a zero gap means the selected length is optimal among individual lengths. It says nothing about the improvement possible with mixtures.
