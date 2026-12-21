/* Shared sparse traversals for independent PerDif queries. */
#include "diffusion/internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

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
        free(w->heldout);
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

void pd_advance_block(const perdif_model *m, size_t width, const double *x, double *y) {
    if (width == 1)
        pd_advance(m, x, y);
    else if (use_pull(m->incoming, x))
        pull(m, x, y);
    else
        push(m, x, y);
}

typedef struct {
    const perdif_query *test;
    const perdif_walk_tile *tile;
    perdif_reuse_status status[WIDTH];
} paired_block;

// The seeded training state is also a membership index. Use the idle next
// buffer to reject duplicate test IDs, tagging each lane with a different mark.
static perdif_status check_pair(const perdif_model *m, const perdif_query *train,
                                paired_block *pair, size_t count, size_t width,
                                const double *seed, double *seen) {
    memset(seen, 0, m->n * sizeof(*seen));
    for (size_t l = 0; l < count; ++l) {
        perdif_items h = pair->test[l].history, c = pair->test[l].candidates;
        if (!h.ids || !h.count || h.count > m->n || !c.ids)
            return PERDIF_INVALID_ARGUMENT;
        uint64_t added = train[l].candidates.ids[0];
        int eligible = h.count == train[l].history.count + 1;
        for (size_t i = 0; i < h.count; ++i) {
            uint64_t id = h.ids[i];
            if (id >= m->n || seen[id] == l + 1)
                return PERDIF_INVALID_ARGUMENT;
            seen[id] = l + 1;
            if (id != added && !seed[width * id + l])
                eligible = 0;
        }
        for (size_t i = 0; i < c.count; ++i)
            if (c.ids[i] >= m->n)
                return PERDIF_INVALID_ARGUMENT;
        pair->status[l] = eligible ? PERDIF_REUSE_APPLIED : PERDIF_REUSE_HISTORY;
    }
    return PERDIF_OK;
}

// SHARED_SEED is internal to paired scoring. Every lane has the same
// validated one-item history but its own candidates and fit.
typedef enum { ORDINARY, FITTING, SHARED_SEED } block_kind;

// Propagate every intermediate node. Only the stored output is restricted
// to candidates. Unused lanes contain zeros, and never write to the output.
static perdif_status block(const perdif_model *m, perdif_workspace *w,
                           const perdif_query *q, size_t count, block_kind kind,
                           const double *theta, double *out, paired_block *pair) {
    size_t width = count == 1 || kind == SHARED_SEED ? 1 : WIDTH;
    size_t steps = w->k + 1, r = q->candidates.count;
    size_t cols = r ? r : m->n;
    double *x = w->state, *y = x + m->n * width;
    memset(x, 0, width * m->n * sizeof(*x));
    size_t last = theta ? 0 : w->k;
    for (size_t l = 0; l < count; ++l) {
        perdif_items h = q[l].history, c = q[l].candidates;
        if (!h.count || !h.ids || h.count > m->n || (r && !c.ids))
            return PERDIF_INVALID_ARGUMENT;
        if (kind != SHARED_SEED || l == 0) {
            double mass = 1.0 / h.count;
            for (size_t i = 0; i < h.count; ++i) {
                uint64_t id = h.ids[i];
                if (id >= m->n || x[width * id + l] != 0)
                    return PERDIF_INVALID_ARGUMENT;
                x[width * id + l] = mass;
            }
        }
        for (size_t i = 0; i < r; ++i) {
            uint64_t id = c.ids[i];
            if (id >= m->n ||
                (kind == FITTING && (x[width * id + l] || (i && id == c.ids[0]))))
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
    if (pair) {
        perdif_status status = check_pair(m, q, pair, count, width, x, y);
        if (status != PERDIF_OK)
            return status;
    }
    if (theta)
        memset(out, 0, count * cols * sizeof(double));
    for (size_t t = 0; t <= last; ++t) {
        if (t) {
            pd_advance_block(m, width, x, y);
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
                if (pair && pair->status[l] == PERDIF_REUSE_APPLIED) {
                    perdif_items c = pair->test[l].candidates;
                    double *extra = w->heldout + (l * steps + t) * c.count;
                    for (size_t i = 0; i < c.count; ++i)
                        extra[i] = x[width * c.ids[i] + l];
                }
            } else if (theta[l * steps + t] != 0) {
                double weight = theta[l * steps + t];
                double *row = out + l * cols;
                const double *lane = x + (width == 1 ? 0 : l);
                for (size_t i = 0; i < cols; ++i)
                    row[i] += weight * lane[width * (r ? ids[i] : i)];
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
        perdif_status status = block(m, w, q + i, n, ORDINARY, NULL, walks + i * stride, NULL);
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
        perdif_status status = block(m, w, q + i, n, ORDINARY,
                                     theta + i * (w->k + 1), scores + i * cols, NULL);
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

// Reuse is an algebraic identity, not a bitwise identity. Replay any
// ambiguous target comparison with the unmodified test queries and weights.
static int ambiguous(perdif_items candidates, const double *scores) {
    for (size_t i = 1; i < candidates.count; ++i)
        if (fabs(scores[i] - scores[0]) <= 2e-12 && candidates.ids[i] != candidates.ids[0])
            return 1;
    return 0;
}

// Phase VI computes the correction within a block. A prepared tile instead
// supplies the same single-item responses to any number of independent blocks.
static perdif_status corrections(const perdif_model *m, perdif_workspace *w,
                                 const perdif_query *train, paired_block *pair, size_t n,
                                 const double *theta, double *scores) {
    if (pair->tile) {
        for (size_t l = 0; l < n; ++l) {
            if (pair->status[l] == PERDIF_REUSE_HISTORY)
                continue; // Handle alongside any tie replays after combining the walks.
            perdif_items c = pair->test[l].candidates;
            perdif_status status = pd_tile_score(pair->tile, train[l].candidates.ids[0], c,
                                                theta + l * (w->k + 1), scores + l * c.count);
            if (status != PERDIF_OK)
                return status;
        }
        return PERDIF_OK;
    }
    perdif_query queries[WIDTH];
    block_kind kind = SHARED_SEED;
    for (size_t l = 0; l < n; ++l) {
        queries[l] = pair->test[l];
        if (pair->status[l] == PERDIF_REUSE_APPLIED)
            queries[l].history = (perdif_items){train[l].candidates.ids, 1};
        if (pair->status[l] != PERDIF_REUSE_APPLIED ||
            train[l].candidates.ids[0] != train[0].candidates.ids[0])
            kind = ORDINARY;
    }
    return block(m, w, queries, n, kind, theta, scores, NULL);
}

static perdif_status score_pair(const perdif_model *m, perdif_workspace *w,
                                const perdif_query *train, paired_block *pair, size_t n,
                                const double *theta, double *scores) {
    size_t steps = w->k + 1, r = pair->test->candidates.count;
    perdif_status status = corrections(m, w, train, pair, n, theta, scores);
    if (status != PERDIF_OK)
        return status;
    int replay = 0;
    for (size_t l = 0; l < n; ++l) {
        if (pair->status[l] == PERDIF_REUSE_HISTORY) {
            if (pair->tile)
                replay = 1;
            continue;
        }
        // Uniform mass on S union {v} = (|S| p_S + e_v) / (|S| + 1).
        double count = train[l].history.count, scale = 1.0 / (count + 1.0);
        double *row = scores + l * r;
        for (size_t i = 0; i < r; ++i)
            row[i] *= scale;
        for (size_t t = 0; t < steps; ++t) {
            double weight = (count * scale) * theta[l * steps + t];
            if (weight == 0)
                continue;
            const double *base = w->heldout + (l * steps + t) * r;
            for (size_t i = 0; i < r; ++i)
                row[i] += weight * base[i];
        }
        if (ambiguous(pair->test[l].candidates, row)) {
            pair->status[l] = PERDIF_REUSE_TIE;
            replay = 1;
        }
    }
    if (replay) {
        // Preserve the original lane width and traversal choices. The extra
        // landings are now dead, so the replay needs no further allocation.
        status = block(m, w, pair->test, n, ORDINARY, theta, w->heldout, NULL);
        if (status == PERDIF_OK)
            for (size_t l = 0; l < n; ++l)
                if (pair->status[l] != PERDIF_REUSE_APPLIED)
                    memcpy(scores + l * r, w->heldout + l * r, r * sizeof(*scores));
    }
    return status;
}

static perdif_status prepare_pair(const perdif_model *m, perdif_workspace *w,
                                  const perdif_query *test, size_t count) {
    size_t r = test->candidates.count;
    if (!valid_batch(m, w, test, count) || !r || r > SIZE_MAX / sizeof(double) / count ||
        r > SIZE_MAX / sizeof(double) / WIDTH / (w->k + 1))
        return PERDIF_INVALID_ARGUMENT;
    if (r != w->heldout_rows) {
        double *extra = realloc(w->heldout, WIDTH * (w->k + 1) * r * sizeof(*extra));
        if (!extra)
            return PERDIF_OUT_OF_MEMORY;
        w->heldout = extra;
        w->heldout_rows = r;
    }
    return PERDIF_OK;
}

static perdif_status fit_batch(
    const perdif_model *m, perdif_workspace *w, const perdif_query *q, size_t count,
    perdif_strategy strategy, perdif_loss loss, double *theta, double *mu,
    perdif_solver solver, perdif_projection projection, perdif_diagnostics *diagnostics,
    perdif_solver_info *info, const perdif_query *test, double *scores, perdif_reuse_status *reuse,
    const perdif_walk_tile *tile) {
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
    if (test) {
        status = prepare_pair(m, w, test, count);
        if (status != PERDIF_OK)
            return status;
    }
    size_t steps = w->k + 1;
    for (size_t i = 0; i < count; i += WIDTH) {
        size_t n = count - i < WIDTH ? count - i : WIDTH;
        paired_block pair = {.test = test ? test + i : NULL, .tile = tile};
        status = block(m, w, q + i, n, FITTING, NULL, w->walks, test ? &pair : NULL);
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
        if (test) {
            status = score_pair(m, w, q + i, &pair, n, theta + i * steps,
                                scores + i * test->candidates.count);
            if (status != PERDIF_OK)
                return status;
            if (reuse)
                memcpy(reuse + i, pair.status, n * sizeof(*reuse));
        }
    }
    return PERDIF_OK;
}

perdif_status perdif_fit_batch_with_solver(
    const perdif_model *m, perdif_workspace *w, const perdif_query *q, size_t count,
    perdif_strategy strategy, perdif_loss loss, double *theta, double *mu,
    perdif_solver solver, perdif_projection projection, perdif_diagnostics *diagnostics,
    perdif_solver_info *info) {
    return fit_batch(m, w, q, count, strategy, loss, theta, mu, solver, projection,
                     diagnostics, info, NULL, NULL, NULL, NULL);
}

perdif_status perdif_fit_score_batch(
    const perdif_model *m, perdif_workspace *w, const perdif_query *train,
    const perdif_query *test, size_t count, perdif_strategy strategy, perdif_loss loss,
    double *theta, double *mu, double *scores, perdif_solver solver, perdif_projection projection,
    perdif_diagnostics *diagnostics, perdif_solver_info *info, perdif_reuse_status *reuse) {
    if (!test || !scores)
        return PERDIF_INVALID_ARGUMENT;
    return fit_batch(m, w, train, count, strategy, loss, theta, mu, solver, projection,
                     diagnostics, info, test, scores, reuse, NULL);
}

perdif_status perdif_fit_score_tiled(
    const perdif_walk_tile *tile, perdif_workspace *w, const perdif_query *train,
    const perdif_query *test, size_t count, perdif_strategy strategy, perdif_loss loss,
    double *theta, double *mu, double *scores, perdif_solver solver, perdif_projection projection,
    perdif_diagnostics *diagnostics, perdif_solver_info *info, perdif_reuse_status *reuse) {
    if (!tile || !w || tile->k != w->k || !test || !scores)
        return PERDIF_INVALID_ARGUMENT;
    return fit_batch(tile->model, w, train, count, strategy, loss, theta, mu, solver, projection,
                     diagnostics, info, test, scores, reuse, tile);
}
