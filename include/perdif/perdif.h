/*
 * PerDif — Personalized Diffusions for Top-N Recommendation.
 * C11 interface. All IDs and offsets are zero-based.
 *
 * Inputs are borrowed for the duration of a call. The caller supplies disjoint
 * output buffers of the sizes specified below. On error, discard their contents.
 * Models are immutable and may be shared by threads until the last call returns.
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

/** One target at scores[0]. Tied negatives rank ahead. Misses return zeros. */
PERDIF_API perdif_status perdif_evaluate(
    const double *scores, size_t count, size_t top_n, perdif_metrics *out);

#ifdef __cplusplus
}
#endif
#endif
