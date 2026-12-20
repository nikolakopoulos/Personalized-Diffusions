/*
 * Personalized diffusions for top-N recommendation.
 * Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
 */
#include "internal/model.h"
#include "optimization/fit.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *perdif_strerror(perdif_status status) {
    switch (status) {
    case PERDIF_OK: return "success";
    case PERDIF_INVALID_ARGUMENT: return "invalid argument or dimensions";
    case PERDIF_OUT_OF_MEMORY: return "memory allocation failed";
    case PERDIF_NUMERICAL_ERROR: return "numerical error";
    default: return "unknown PerDif status";
    }
}

static int valid_shape(const perdif_model *model, perdif_items history, size_t k) {
    return model && history.ids && history.count && history.count <= model->n &&
           k < SIZE_MAX / sizeof(double);
}

// A single traversal powers fitting, scoring, and validation. For scoring,
// accumulate the weighted sum without storing a dense (K+1) by items matrix.
static perdif_status traverse(const perdif_model *model, perdif_items history,
                              perdif_items candidates, size_t k,
                              const double *theta, double *out) {
    double *work = calloc(model->n, 2 * sizeof(double));
    if (!work)
        return PERDIF_OUT_OF_MEMORY;
    double *p = work, *next = work + model->n;
    double mass = 1.0 / history.count;
    for (size_t i = 0; i < history.count; ++i) {
        uint64_t item = history.ids[i];
        if (item >= model->n || p[item] != 0) {
            free(work);
            return PERDIF_INVALID_ARGUMENT;
        }
        p[item] = mass;
    }
    if (theta)
        memset(out, 0, model->n * sizeof(*out));
    for (size_t step = 0; step <= k; ++step) {
        if (step) {
            pd_advance(model, p, next);
            double *tmp = p;
            p = next;
            next = tmp;
        }
        if (theta) {
            for (size_t i = 0; i < model->n; ++i)
                out[i] += theta[step] * p[i];
        } else {
            for (size_t i = 0; i < candidates.count; ++i)
                out[step * candidates.count + i] = p[candidates.ids[i]];
        }
    }
    free(work);
    return PERDIF_OK;
}

perdif_status perdif_walks(const perdif_model *model, perdif_items history,
                           perdif_items candidates, size_t k, double *walks) {
    if (!valid_shape(model, history, k) || !walks || !candidates.ids ||
        !candidates.count || candidates.count > SIZE_MAX / sizeof(double) / (k + 1))
        return PERDIF_INVALID_ARGUMENT;
    for (size_t i = 0; i < candidates.count; ++i)
        if (candidates.ids[i] >= model->n)
            return PERDIF_INVALID_ARGUMENT;
    return traverse(model, history, candidates, k, NULL, walks);
}

int pd_valid_theta(size_t k, const double *theta) {
    double total = 0;
    for (size_t step = 0; step <= k; ++step) {
        if (!isfinite(theta[step]) || theta[step] < 0)
            return 0;
        total += theta[step];
    }
    return fabs(total - 1.0) <= 1e-8;
}

perdif_status perdif_score(const perdif_model *model, perdif_items history,
                           size_t k, const double *theta, double *scores) {
    if (!valid_shape(model, history, k) || !theta || !scores)
        return PERDIF_INVALID_ARGUMENT;
    if (!pd_valid_theta(k, theta))
        return PERDIF_INVALID_ARGUMENT;
    return traverse(model, history, (perdif_items){0}, k, theta, scores);
}

// Convert step weights to continuation probabilities in chronological order.
// Tail sums avoid subtracting nearly equal numbers. Earlier decisions cease
// to affect the final distribution once a restart is certain.
void pd_continuation(const double *theta, size_t k, double *mu) {
    double tail = theta[k];
    for (size_t i = k; i > 0; --i) {
        double total = tail + theta[i - 1];
        mu[k - i] = total > 0 ? tail / total : 0;
        tail = total;
    }
}

perdif_status perdif_fit(const perdif_model *model, perdif_items history,
                         perdif_items candidates, size_t k, perdif_strategy strategy,
                         perdif_loss loss, double *theta, double *mu) {
    if (!valid_shape(model, history, k) || !theta || !candidates.ids ||
        pd_validate_fit(candidates.count, k + 1, strategy, loss) != PERDIF_OK)
        return PERDIF_INVALID_ARGUMENT;

    double *walks = calloc((k + 1) * candidates.count, sizeof(*walks));
    if (!walks)
        return PERDIF_OUT_OF_MEMORY;
    perdif_status status = perdif_walks(model, history, candidates, k, walks);
    if (status == PERDIF_OK) {
        // Nonzero mass at step zero means a candidate leaked into the history.
        for (size_t i = 0; i < candidates.count; ++i) {
            if (walks[i] != 0 || (i && candidates.ids[i] == candidates.ids[0])) {
                status = PERDIF_INVALID_ARGUMENT;
                break;
            }
        }
    }
    if (status == PERDIF_OK)
        status = pd_optimize(candidates.count, k + 1, walks, strategy, loss, theta);
    free(walks);
    if (status == PERDIF_OK && mu)
        pd_continuation(theta, k, mu);
    return status;
}

perdif_status perdif_evaluate(const double *scores, size_t count, size_t top_n,
                              perdif_metrics *out) {
    if (!scores || !count || !top_n || !out || !isfinite(scores[0]))
        return PERDIF_INVALID_ARGUMENT;
    size_t rank = 1;
    for (size_t i = 1; i < count; ++i) {
        if (!isfinite(scores[i]))
            return PERDIF_INVALID_ARGUMENT;
        rank += scores[i] >= scores[0];
    }
    *out = rank <= top_n
        ? (perdif_metrics){1.0, 1.0 / rank, 1.0 / log2(1.0 + rank)}
        : (perdif_metrics){0};
    return PERDIF_OK;
}
