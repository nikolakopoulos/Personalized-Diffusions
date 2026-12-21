/* Shared sparse traversals for independent PerDif queries. */
#include "internal/model.h"
#include "optimization/fit.h"

#include <stdlib.h>
#include <string.h>

enum { WIDTH = 8 };

struct perdif_workspace {
    size_t nodes, k;
    double *state;
    // Lazy storage for one block of training walks and one reusable optimizer.
    double *walks;
    size_t rows;
    perdif_strategy strategy;
    perdif_loss loss;
    pd_fit_workspace *fit;
};

perdif_status perdif_workspace_create(perdif_workspace **out, size_t n, size_t k) {
    if (!out)
        return PERDIF_INVALID_ARGUMENT;
    *out = NULL;
    if (!n || n > SIZE_MAX / sizeof(double) / (2 * WIDTH) || k >= SIZE_MAX / sizeof(double))
        return PERDIF_INVALID_ARGUMENT;
    perdif_workspace *w = calloc(1, sizeof(*w));
    if (!w)
        return PERDIF_OUT_OF_MEMORY;
    w->nodes = n;
    w->k = k;
    w->state = malloc(2 * WIDTH * n * sizeof(double));
    if (!w->state) {
        free(w);
        return PERDIF_OUT_OF_MEMORY;
    }
    *out = w;
    return PERDIF_OK;
}

void perdif_workspace_free(perdif_workspace *w) {
    if (w) {
        pd_fit_free(w->fit);
        free(w->walks);
        free(w->state);
        free(w);
    }
}

static perdif_status prepare_fit(perdif_workspace *w, size_t r, perdif_strategy strategy,
                                 perdif_loss loss) {
    if (w->fit && w->rows == r && w->strategy == strategy && w->loss == loss)
        return PERDIF_OK;
    if (pd_validate_fit(r, w->k + 1, strategy, loss) != PERDIF_OK ||
        r > SIZE_MAX / sizeof(double) / WIDTH / (w->k + 1))
        return PERDIF_INVALID_ARGUMENT;

    pd_fit_workspace *fit = NULL;
    perdif_status status = pd_fit_create(&fit, r, w->k + 1, strategy, loss);
    if (status != PERDIF_OK)
        return status;
    if (w->rows != r) {
        double *walks = realloc(w->walks, WIDTH * r * (w->k + 1) * sizeof(double));
        if (!walks) {
            pd_fit_free(fit);
            return PERDIF_OUT_OF_MEMORY;
        }
        w->walks = walks;
    }
    pd_fit_free(w->fit);
    w->fit = fit;
    w->rows = r;
    w->strategy = strategy;
    w->loss = loss;
    return PERDIF_OK;
}

static int active_row(const double *row) {
    int active = 0;
    for (size_t l = 0; l < WIDTH; ++l)
        active |= row[l] != 0;
    return active;
}

// Sparse frontiers benefit from skipping whole rows. For dense frontiers
// gather each destination once, keeping its eight partial sums local.
static int use_pull(const pd_incoming *in, const double *x) {
    if (!in)
        return 0;
    size_t active = 0;
    for (size_t s = 0; s < in->samples; ++s)
        active += active_row(x + WIDTH * in->source[s]);
    return 4 * active >= 3 * in->samples; // Forced pull has zero samples.
}

static void pull(const perdif_model *m, const double *restrict x, double *restrict y) {
    const pd_incoming *in = m->incoming;
    for (size_t i = 0; i < m->n; ++i) {
        double sum[WIDTH] = {0};
        for (size_t j = in->offsets[i]; j < in->offsets[i + 1]; ++j) {
            const double *row = x + WIDTH * in->sources[j];
            double weight = in->weights[j];
            for (size_t l = 0; l < WIDTH; ++l)
                sum[l] += row[l] * weight;
        }
        for (size_t l = 0; l < WIDTH; ++l)
            y[WIDTH * i + l] = sum[l] + x[WIDTH * i + l] * m->stay[i];
    }
}

// All lanes see the original source and edge order, including duplicate
// edges. Apply the diagonal last, just as in the scalar propagation.
static void push(const perdif_model *m, const double *restrict x, double *restrict y) {
    memset(y, 0, WIDTH * m->n * sizeof(*y));
    for (size_t i = 0; i < m->n; ++i) {
        const double *row = x + WIDTH * i;
        if (!active_row(row))
            continue;
        for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j) {
            double *dest = y + WIDTH * m->columns[j];
            const double weight = m->weights[j];
            for (size_t l = 0; l < WIDTH; ++l)
                dest[l] += row[l] * weight;
        }
    }
    for (size_t i = 0; i < m->n; ++i)
        for (size_t l = 0; l < WIDTH; ++l)
            y[WIDTH * i + l] += x[WIDTH * i + l] * m->stay[i];
}

// Propagate every intermediate node. Only the stored output is restricted
// to candidates. Unused lanes contain zeros, and never write to the output.
static perdif_status block(const perdif_model *m, perdif_workspace *w,
                           const perdif_query *q, size_t count, int fitting,
                           const double *theta, double *out) {
    size_t width = count == 1 ? 1 : WIDTH;
    size_t steps = w->k + 1, r = q->candidates.count;
    size_t cols = r ? r : m->n;
    double *x = w->state, *y = x + m->n * width;
    memset(x, 0, width * m->n * sizeof(*x));
    size_t last = theta ? 0 : w->k;
    for (size_t l = 0; l < count; ++l) {
        perdif_items h = q[l].history, c = q[l].candidates;
        if (!h.count || !h.ids || h.count > m->n || (r && !c.ids))
            return PERDIF_INVALID_ARGUMENT;
        double mass = 1.0 / h.count;
        for (size_t i = 0; i < h.count; ++i) {
            uint64_t id = h.ids[i];
            if (id >= m->n || x[width * id + l] != 0)
                return PERDIF_INVALID_ARGUMENT;
            x[width * id + l] = mass;
        }
        for (size_t i = 0; i < r; ++i) {
            uint64_t id = c.ids[i];
            if (id >= m->n || (fitting && (x[width * id + l] || (i && id == c.ids[0]))))
                return PERDIF_INVALID_ARGUMENT;
        }
        if (theta) {
            const double *weights = theta + l * steps;
            if (!pd_valid_theta(w->k, weights))
                return PERDIF_INVALID_ARGUMENT;
            size_t t = w->k;
            while (t > last && weights[t] == 0)
                --t;
            last = t;
        }
    }
    if (theta)
        memset(out, 0, count * cols * sizeof(double));
    for (size_t t = 0; t <= last; ++t) {
        if (t) {
            if (width == 1)
                pd_advance(m, x, y);
            else if (use_pull(m->incoming, x))
                pull(m, x, y);
            else
                push(m, x, y);
            double *swap = x;
            x = y;
            y = swap;
        }
        for (size_t l = 0; l < count; ++l) {
            const uint64_t *ids = q[l].candidates.ids;
            if (!theta) {
                double *row = out + (l * steps + t) * r;
                for (size_t i = 0; i < r; ++i)
                    row[i] = x[width * ids[i] + l];
            } else if (theta[l * steps + t] != 0) {
                double weight = theta[l * steps + t];
                double *row = out + l * cols;
                for (size_t i = 0; i < cols; ++i)
                    row[i] += weight * x[width * (r ? ids[i] : i) + l];
            }
        }
    }
    return PERDIF_OK;
}

static int valid_batch(const perdif_model *m, const perdif_workspace *w,
                       const perdif_query *q, size_t count) {
    if (!m || !w || m->n != w->nodes || !q || !count ||
        count > SIZE_MAX / sizeof(*q) || count > SIZE_MAX / sizeof(double) / (w->k + 1))
        return 0;
    for (size_t i = 1; i < count; ++i)
        if (q[i].candidates.count != q->candidates.count)
            return 0;
    return 1;
}

perdif_status perdif_walks_batch(const perdif_model *m, perdif_workspace *w,
                                 const perdif_query *q, size_t count, double *walks) {
    if (!valid_batch(m, w, q, count) || !walks || !q->candidates.count ||
        q->candidates.count > SIZE_MAX / sizeof(double) / count / (w->k + 1))
        return PERDIF_INVALID_ARGUMENT;
    size_t stride = q->candidates.count * (w->k + 1);
    for (size_t i = 0; i < count; i += WIDTH) {
        size_t n = count - i < WIDTH ? count - i : WIDTH;
        perdif_status status = block(m, w, q + i, n, 0, NULL, walks + i * stride);
        if (status != PERDIF_OK)
            return status;
    }
    return PERDIF_OK;
}

perdif_status perdif_score_batch(const perdif_model *m, perdif_workspace *w,
                                 const perdif_query *q, size_t count,
                                 const double *theta, double *scores) {
    if (!valid_batch(m, w, q, count) || !theta || !scores)
        return PERDIF_INVALID_ARGUMENT;
    size_t cols = q->candidates.count ? q->candidates.count : m->n;
    if (cols > SIZE_MAX / sizeof(double) / count)
        return PERDIF_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; i += WIDTH) {
        size_t n = count - i < WIDTH ? count - i : WIDTH;
        perdif_status status = block(m, w, q + i, n, 0, theta + i * (w->k + 1), scores + i * cols);
        if (status != PERDIF_OK)
            return status;
    }
    return PERDIF_OK;
}

perdif_status perdif_fit_batch(const perdif_model *m, perdif_workspace *w,
                               const perdif_query *q, size_t count, perdif_strategy strategy,
                               perdif_loss loss, double *theta, double *mu) {
    return perdif_fit_batch_ex(m, w, q, count, strategy, loss, theta, mu,
                               PERDIF_PROJECTION_AUTO, NULL);
}

perdif_status perdif_fit_batch_ex(const perdif_model *m, perdif_workspace *w,
                                  const perdif_query *q, size_t count, perdif_strategy strategy,
                                  perdif_loss loss, double *theta, double *mu,
                                  perdif_projection projection, perdif_diagnostics *diagnostics) {
    return perdif_fit_batch_with_solver(m, w, q, count, strategy, loss, theta, mu,
                                        PERDIF_SOLVER_PROJECTED, projection, diagnostics, NULL);
}

perdif_status perdif_fit_batch_with_solver(
    const perdif_model *m, perdif_workspace *w, const perdif_query *q, size_t count,
    perdif_strategy strategy, perdif_loss loss, double *theta, double *mu,
    perdif_solver solver, perdif_projection projection, perdif_diagnostics *diagnostics,
    perdif_solver_info *info) {
    if (!valid_batch(m, w, q, count) || !theta ||
        (unsigned)solver > PERDIF_SOLVER_HULL ||
        (solver == PERDIF_SOLVER_HULL && strategy != PERDIF_DICTIONARY &&
         strategy != PERDIF_PPR && strategy != PERDIF_HK) ||
        (info && count > SIZE_MAX / sizeof(*info)) ||
        (unsigned)projection > PERDIF_PROJECTION_REUSE ||
        (diagnostics && count > SIZE_MAX / sizeof(*diagnostics)))
        return PERDIF_INVALID_ARGUMENT;
    perdif_status status = prepare_fit(w, q->candidates.count, strategy, loss);
    if (status != PERDIF_OK)
        return status;
    size_t steps = w->k + 1;
    for (size_t i = 0; i < count; i += WIDTH) {
        size_t n = count - i < WIDTH ? count - i : WIDTH;
        status = block(m, w, q + i, n, 1, NULL, w->walks);
        if (status != PERDIF_OK)
            return status;
        for (size_t l = 0; l < n; ++l) {
            double *weights = theta + (i + l) * steps;
            const double *walks = w->walks + l * steps * w->rows;
            perdif_diagnostics *d = diagnostics ? diagnostics + i + l : NULL;
            perdif_solver_info *record = info ? info + i + l : NULL;
            if (solver == PERDIF_SOLVER_HULL) {
                status = pd_fit_run_hull(w->fit, walks, weights, projection, d, record);
            } else {
                status = pd_fit_run_ex(w->fit, walks, weights, projection, d);
                if (record)
                    *record = (perdif_solver_info){.used = PERDIF_SOLVER_PROJECTED};
            }
            if (status != PERDIF_OK)
                return status;
            if (mu)
                pd_continuation(weights, w->k, mu + (i + l) * w->k);
        }
    }
    return PERDIF_OK;
}
