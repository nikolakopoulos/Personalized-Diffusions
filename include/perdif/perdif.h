/*
 * PerDif — Personalized Diffusions for Top-N Recommendation.
 * C11 interface. All IDs and offsets are zero-based.
 *
 * Inputs are borrowed for the duration of a call. The caller supplies disjoint
 * output buffers of the sizes specified below. On error, discard their contents.
 * Models are immutable and may be shared. Keep them alive through all calls and tiles.
 * No library function performs file I/O, prints diagnostics or exits the process.
 */
#ifndef PERDIF_PERDIF_H
#define PERDIF_PERDIF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PERDIF_API __attribute__((visibility("default")))
#else
#define PERDIF_API
#endif

typedef struct perdif_model perdif_model;

typedef enum {
    PERDIF_OK = 0,
    PERDIF_INVALID_ARGUMENT,
    PERDIF_OUT_OF_MEMORY,
    PERDIF_NUMERICAL_ERROR
} perdif_status;

typedef enum {
    PERDIF_FREE = 0,        /**< Fit weights directly on the simplex. */
    PERDIF_SINGLE_BEST,     /**< Choose a single length from 0 through K. */
    PERDIF_PPR,             /**< Mix truncated personalized PageRank profiles. */
    PERDIF_HK,              /**< Mix truncated heat kernel profiles. */
    PERDIF_DICTIONARY       /**< Mix both families of profiles. */
} perdif_strategy;

typedef enum {
    PERDIF_RMSE = 0,        /**< Squared error against a one-hot target. */
    PERDIF_PAIRWISE         /**< Squared error on the original pairwise design. */
} perdif_loss;

/** Direction of batched graph traversal. Scalar calls always push. */
typedef enum {
    PERDIF_TRAVERSAL_PUSH = 0, /**< Outgoing CSR, skipping inactive sources (default). */
    PERDIF_TRAVERSAL_PULL,     /**< Gather each destination from a stable incoming index. */
    PERDIF_TRAVERSAL_AUTO      /**< Choose per step using sampled active edge coverage. */
} perdif_traversal;

/** Independent policies for eight-lane sparse push and pull. */
typedef enum {
    PERDIF_KERNEL_AUTO = 0, /**< Use a measured fast path when applicable. */
    PERDIF_KERNEL_PORTABLE, /**< Use the C kernel, allowing compiler vectorization. */
    PERDIF_KERNEL_NATIVE    /**< Prefer CPU intrinsics, with a portable fallback. */
} perdif_kernel;

/** Best available eight-lane implementation for NATIVE, as a static string. */
PERDIF_API const char *perdif_sparse_backend(void);

/** Simplex projection for batched fitting. The scalar API stays on BASELINE. */
typedef enum {
    PERDIF_PROJECTION_AUTO = 0, /**< Verified reuse with SIMD when compiled in. */
    PERDIF_PROJECTION_BASELINE, /**< Recompute the active set at every iteration. */
    PERDIF_PROJECTION_REUSE     /**< Verified reuse with portable C kernels. */
} perdif_projection;

/** Numerical method for batched fitting. */
typedef enum {
    PERDIF_SOLVER_PROJECTED = 0, /**< Projected gradient, the default for all existing calls. */
    PERDIF_SOLVER_HULL           /**< Pairwise Frank-Wolfe for mixtures of diffusion profiles. */
} perdif_solver;

/** Optional per-user record. A hull request with used == PROJECTED restarted. */
typedef struct {
    perdif_solver used; /**< Solver that returned the coefficients. */
    size_t transfers;   /**< Completed hull transfers, including before any restart. */
} perdif_solver_info;

typedef enum {
    PERDIF_STOP_TOLERANCE = 0,  /**< Maximum coordinate change at most 1e-6. */
    PERDIF_STOP_LIMIT,          /**< 10,000 iterations without satisfying tolerance. */
    PERDIF_STOP_ZERO_CURVATURE, /**< Squared Gram norm zero in working precision. */
    PERDIF_STOP_SINGLE_BEST,    /**< Exhaustively compared the individual lengths. */
    PERDIF_STOP_GAP             /**< Hull solution passed the absolute gap check. */
} perdif_stop_reason;

/**
 * One record per user. For dictionaries the simplex variable x is the
 * profile mixture, for Free it is theta. Diagnostics never control stopping.
 */
typedef struct {
    size_t iterations, projections_reused;
    perdif_stop_reason reason;
    double max_change;  /**< Final infinity-norm step, zero if no iterations. */
    double objective;   /**< Full sum of squared residuals for the selected loss. */
    double dual_gap;    /**< x'gradient - min(gradient), zero for the discrete optimum. */
    double feasibility; /**< max(abs(sum(x) - 1), max_j(-x[j])). */
} perdif_diagnostics;

/** Static name of the compiled AUTO backend for 15 and 30 coordinates. */
PERDIF_API const char *perdif_projection_backend(void);

typedef struct {
    const uint64_t *ids;
    size_t count;
} perdif_items;

typedef struct {
    double hr, arhr, ndcg;
} perdif_metrics;

/** A static diagnostic string. Do not free it. */
PERDIF_API const char *perdif_strerror(perdif_status status);

/**
 * Copy and normalize a square, nonnegative item model in outgoing CSR order.
 * offsets has n_items + 1 entries, starts at 0 and ends at nnz. columns and
 * weights have nnz entries each and may be NULL when nnz is zero. Weights
 * must be finite. Duplicate edges add. Empty rows become absorbing states.
 * On success, release *out with perdif_model_free. On failure *out is NULL.
 */
PERDIF_API perdif_status perdif_model_create(
    perdif_model **out, size_t n_items, size_t nnz, const uint64_t *offsets,
    const uint64_t *columns, const double *weights);

/**
 * As perdif_model_create, with an explicit traversal policy. PULL and AUTO
 * build one additional read-only incoming index per model. Singleton batches
 * still use scalar propagation. The original constructor selects PUSH.
 */
PERDIF_API perdif_status perdif_model_create_ex(
    perdif_model **out, size_t n_items, size_t nnz, const uint64_t *offsets,
    const uint64_t *columns, const double *weights, perdif_traversal traversal);

/**
 * Optional user-item walk. Build a new independent model with n_users user
 * nodes followed by the original item nodes. histories has n_users entries,
 * each listing distinct original item IDs. Cross between node types with
 * probability alpha in [0,1]. For scoring, seed one user node and shift all
 * item IDs by n_users. The output model has n_users + n_items nodes.
 */
PERDIF_API perdif_status perdif_model_bipartite(
    perdif_model **out, const perdif_model *items, size_t n_users,
    const perdif_items *histories, double alpha);

PERDIF_API size_t perdif_model_size(const perdif_model *model);
PERDIF_API void perdif_model_free(perdif_model *model);  /**< NULL is a no-op. */

/**
 * Start uniformly on the nonempty, duplicate-free history. Store landing
 * probabilities in walks[step * candidates.count + candidate] for steps
 * 0 through K inclusive. Supply (K + 1) * candidates.count doubles.
 * Use at least one candidate. Candidates may include previously seen items.
 */
PERDIF_API perdif_status perdif_walks(
    const perdif_model *model, perdif_items history, perdif_items candidates,
    size_t k, double *walks);

/**
 * Fit one user. Supply the held-out target first and at least one negative.
 * All candidates must be absent from history. Repeated negatives count again.
 * K >= 1. K + 1 and candidates.count must fit in a signed CBLAS int.
 * theta[0..K] receives the weights, mu[0..K-1] the continuation probabilities
 * in chronological order. Pass NULL for mu if it is unnecessary.
 */
PERDIF_API perdif_status perdif_fit(
    const perdif_model *model, perdif_items history, perdif_items candidates,
    size_t k, perdif_strategy strategy, perdif_loss loss, double *theta, double *mu);

/**
 * Score all nodes, including previously seen items. Supply K + 1 finite,
 * nonnegative weights summing to one and perdif_model_size(model) doubles
 * for scores. Use the updated history for evaluation on the test split.
 */
PERDIF_API perdif_status perdif_score(
    const perdif_model *model, perdif_items history, size_t k,
    const double *theta, double *scores);

/** One request in a batch. IDs and their order are local to this request. */
typedef struct {
    perdif_items history;
    perdif_items candidates;
} perdif_query;

typedef struct perdif_workspace perdif_workspace;

/**
 * Allocate reusable scratch for models with n_nodes nodes and length K.
 * Use one workspace per concurrent caller. It never owns a model or query.
 * On failure *out is NULL. Freeing NULL is safe.
 */
PERDIF_API perdif_status perdif_workspace_create(
    perdif_workspace **out, size_t n_nodes, size_t k);
/**
 * Select the number of queries processed together (1, 4, 8 or 16), or zero
 * for adaptive batching. Singletons always use scalar propagation. Only
 * eight-lane steps use explicit SIMD. Push and pull may differ. The original
 * constructor selects eight lanes and AUTO for both directions.
 */
PERDIF_API perdif_status perdif_workspace_create_ex(
    perdif_workspace **out, size_t n_nodes, size_t k, size_t batch_width,
    perdif_kernel push, perdif_kernel pull);
PERDIF_API void perdif_workspace_free(perdif_workspace *workspace);

/**
 * Batch calls take count > 0 requests, each with the same candidate count r.
 * They accept arbitrary batch sizes and preserve request and candidate order.
 * The same history and validation rules apply as for the scalar functions.
 * The workspace supplies K. Arrays are contiguous in request-major order.
 *
 * Store count × (K + 1) × r values, then step-major within each request.
 */
PERDIF_API perdif_status perdif_walks_batch(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *queries, size_t count, double *walks);

/** Fit count × (K + 1) weights and optionally count × K continuations.
 * The workspace caches fitting storage for the last (r, strategy, loss).
 */
PERDIF_API perdif_status perdif_fit_batch(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *queries, size_t count, perdif_strategy strategy,
    perdif_loss loss, double *theta, double *mu);

/**
 * Same layout as perdif_fit_batch, with an explicit projection policy.
 * Pass NULL or count caller-owned diagnostic records. The default batch
 * function is equivalent to AUTO with NULL diagnostics. Reuse is local to
 * a single user's iterations. Other simplex sizes use the baseline.
 */
PERDIF_API perdif_status perdif_fit_batch_ex(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *queries, size_t count, perdif_strategy strategy,
    perdif_loss loss, double *theta, double *mu, perdif_projection projection,
    perdif_diagnostics *diagnostics);

/**
 * Explicit solver selection with the same arrays as perdif_fit_batch_ex.
 * Pass NULL or count records for each of diagnostics and info independently.
 *
 * PROJECTED is equivalent to perdif_fit_batch_ex. HULL requires DICTIONARY,
 * PPR or HK. It allows exact zero profile weights and can change test ranks.
 * A zero design keeps the uniform profile mixture. Otherwise a hull result
 * must have simplex violation and an estimated absolute dual gap <= 1e-12.
 * An unresolved fit restarts projected gradient from uniform weights with
 * the supplied projection policy. Check info[i].used to detect a restart.
 *
 * Diagnostics describe the solver that returned the fit. For HULL, iterations
 * counts mass transfers, max_change is the last transfer (zero if none),
 * and projections_reused is zero. The gap is in unaveraged loss units.
 */
PERDIF_API perdif_status perdif_fit_batch_with_solver(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *queries, size_t count, perdif_strategy strategy,
    perdif_loss loss, double *theta, double *mu, perdif_solver solver,
    perdif_projection projection, perdif_diagnostics *diagnostics, perdif_solver_info *info);

/** How the paired batch call produced each user's test scores. */
typedef enum {
    PERDIF_REUSE_APPLIED = 0, /**< Combined training and single-item walks. */
    PERDIF_REUSE_HISTORY,     /**< History differs from the required one-item update. */
    PERDIF_REUSE_TIE          /**< Recomputed a possible tie using the full test history. */
} perdif_reuse_status;

/**
 * Fit as in perdif_fit_batch_with_solver and score paired test queries on
 * the same model. Test candidates have a common positive count s, which
 * can differ from the training count. Supply count × s doubles for scores.
 * The first test candidate is the target. Seen and repeated IDs are allowed.
 * Pass NULL or count records for each of diagnostics, info and reuse.
 *
 * When test history is the union of training history and the validation
 * target, reuse training walks and diffuse only the added item. Otherwise
 * score the original test history. Roundoff can differ from fresh scoring.
 * A near tie with the first candidate triggers fresh scoring as a safeguard.
 * Use separate fit and score calls when identical arithmetic is required.
 */
PERDIF_API perdif_status perdif_fit_score_batch(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *train, const perdif_query *test, size_t count,
    perdif_strategy strategy, perdif_loss loss, double *theta, double *mu,
    double *scores, perdif_solver solver, perdif_projection projection,
    perdif_diagnostics *diagnostics, perdif_solver_info *info, perdif_reuse_status *reuse);

/** Immutable responses to single-item seeds, for use across batches. */
typedef struct perdif_walk_tile perdif_walk_tile;

/**
 * Prepare steps 1 through K for distinct, nonempty item IDs. K >= 1.
 * The tile stores items.count × K × n_nodes doubles and copies the IDs.
 * It borrows the immutable model until freed. The workspace is scratch
 * only and may be reused immediately. On failure *out is NULL.
 */
PERDIF_API perdif_status perdif_walk_tile_create(
    perdif_walk_tile **out, const perdif_model *model, perdif_workspace *workspace,
    perdif_items items);
PERDIF_API void perdif_walk_tile_free(perdif_walk_tile *tile); /**< NULL is safe. */

/**
 * Like perdif_fit_score_batch, using the tile's model. The workspace must
 * match the node count and K used at creation. Each eligible validation
 * target must appear in the tile. Incompatible histories use fresh scoring
 * and do not require an entry. Share a tile across concurrent calls with
 * separate workspaces and outputs. Free it after all calls finish.
 */
PERDIF_API perdif_status perdif_fit_score_tiled(
    const perdif_walk_tile *tile, perdif_workspace *workspace,
    const perdif_query *train, const perdif_query *test, size_t count,
    perdif_strategy strategy, perdif_loss loss, double *theta, double *mu,
    double *scores, perdif_solver solver, perdif_projection projection,
    perdif_diagnostics *diagnostics, perdif_solver_info *info, perdif_reuse_status *reuse);

/** Mix walks using count × (K + 1) weights. Return count × r scores.
 * Set candidates to {NULL, 0} for every request to return count × n_nodes
 * scores in node order. Repeated or previously seen candidates are allowed.
 */
PERDIF_API perdif_status perdif_score_batch(
    const perdif_model *model, perdif_workspace *workspace,
    const perdif_query *queries, size_t count, const double *theta, double *scores);

/** One target at scores[0]. Tied negatives rank ahead. Misses return zeros. */
PERDIF_API perdif_status perdif_evaluate(
    const double *scores, size_t count, size_t top_n, perdif_metrics *out);

#ifdef __cplusplus
}
#endif
#endif
