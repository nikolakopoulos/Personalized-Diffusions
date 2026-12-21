/*
 * Sparse transition matrices for PerDif.
 * Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
 */
#include "internal/model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

size_t perdif_model_size(const perdif_model *model) {
    return model ? model->n : 0;
}

void perdif_model_free(perdif_model *model) {
    if (model) {
        if (model->incoming) {
            free(model->incoming->offsets);
            free(model->incoming->sources);
            free(model->incoming->weights);
            free(model->incoming);
        }
        free(model->offsets);
        free(model->columns);
        free(model->weights);
        free(model->stay);
        free(model);
    }
}

static perdif_model *allocate_model(size_t n, size_t nnz) {
    perdif_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    m->n = n;
    m->offsets = calloc(n + 1, sizeof(*m->offsets));
    m->stay = calloc(n, sizeof(*m->stay));
    if (nnz) {
        m->columns = calloc(nnz, sizeof(*m->columns));
        m->weights = calloc(nnz, sizeof(*m->weights));
    }
    if (!m->offsets || !m->stay || (nnz && (!m->columns || !m->weights))) {
        perdif_model_free(m);
        return NULL;
    }
    return m;
}

// Fill each destination in original CSR order so every summation, even
// across repeated edges, sees the same sequence of terms. Use the offsets
// as insertion cursors, then restore the starts without a scratch array.
static int build_incoming(perdif_model *m, perdif_traversal policy) {
    size_t nnz = m->offsets[m->n];
    pd_incoming *in = m->incoming = calloc(1, sizeof(*in));
    if (!in)
        return 0;
    in->offsets = calloc(m->n + 1, sizeof(*in->offsets));
    in->sources = malloc(nnz * sizeof(*in->sources));
    in->weights = malloc(nnz * sizeof(*in->weights));
    if (!in->offsets || !in->sources || !in->weights)
        return 0;
    for (size_t j = 0; j < nnz; ++j)
        ++in->offsets[m->columns[j] + 1];
    for (size_t i = 1; i <= m->n; ++i)
        in->offsets[i] += in->offsets[i - 1];
    for (size_t i = 0; i < m->n; ++i) {
        for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j) {
            size_t pos = in->offsets[m->columns[j]]++;
            in->sources[pos] = i;
            in->weights[pos] = m->weights[j];
        }
    }
    for (size_t i = m->n; i; --i)
        in->offsets[i] = in->offsets[i - 1];
    in->offsets[0] = 0;

    // Sample uniformly across edges, giving hubs proportional weight.
    if (policy == PERDIF_TRAVERSAL_AUTO) {
        size_t count = nnz < PD_EDGE_SAMPLES ? nnz : PD_EDGE_SAMPLES;
        in->samples = count;
        size_t row = 0;
        for (size_t s = 0; s < count; ++s) {
            size_t edge = (nnz / count) * s + (nnz % count) * s / count + (nnz / count) / 2;
            while (m->offsets[row + 1] <= edge)
                ++row;
            in->source[s] = row;
        }
    }
    return 1;
}

perdif_status perdif_model_create(perdif_model **out, size_t n, size_t nnz,
                                  const uint64_t *offsets, const uint64_t *columns,
                                  const double *weights) {
    return perdif_model_create_ex(out, n, nnz, offsets, columns, weights, PERDIF_TRAVERSAL_PUSH);
}

perdif_status perdif_model_create_ex(perdif_model **out, size_t n, size_t nnz,
                                     const uint64_t *offsets, const uint64_t *columns,
                                     const double *weights, perdif_traversal traversal) {
    if (!out)
        return PERDIF_INVALID_ARGUMENT;
    *out = NULL;
    if (traversal != PERDIF_TRAVERSAL_PUSH && traversal != PERDIF_TRAVERSAL_PULL &&
        traversal != PERDIF_TRAVERSAL_AUTO)
        return PERDIF_INVALID_ARGUMENT;
    if (!n || n >= SIZE_MAX / sizeof(uint64_t) || nnz > SIZE_MAX / sizeof(double) ||
        !offsets || (nnz && (!columns || !weights)) || offsets[0] || offsets[n] != nnz)
        return PERDIF_INVALID_ARGUMENT;

    perdif_model *m = allocate_model(n, nnz);
    if (!m)
        return PERDIF_OUT_OF_MEMORY;

    // Use one common scale, preserving the relative strengths of item rows.
    double max_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (offsets[i] > offsets[i + 1] || offsets[i + 1] > nnz)
            goto invalid;
        double sum = 0;
        for (size_t j = offsets[i]; j < offsets[i + 1]; ++j) {
            if (columns[j] >= n || !isfinite(weights[j]) || weights[j] < 0)
                goto invalid;
            sum += weights[j];
        }
        if (!isfinite(sum)) {
            perdif_model_free(m);
            return PERDIF_NUMERICAL_ERROR;
        }
        m->stay[i] = sum;
        if (sum > max_sum)
            max_sum = sum;
    }
    if (max_sum == 0)
        max_sum = 1; // Empty model: no moves, only self-loops.
    memcpy(m->offsets, offsets, (n + 1) * sizeof(*offsets));
    for (size_t j = 0; j < nnz; ++j) {
        m->columns[j] = columns[j];
        m->weights[j] = weights[j] / max_sum;
    }
    for (size_t i = 0; i < n; ++i)
        m->stay[i] = 1.0 - m->stay[i] / max_sum;
    if (nnz && traversal != PERDIF_TRAVERSAL_PUSH && !build_incoming(m, traversal)) {
        perdif_model_free(m);
        return PERDIF_OUT_OF_MEMORY;
    }
    *out = m;
    return PERDIF_OK;

invalid:
    perdif_model_free(m);
    return PERDIF_INVALID_ARGUMENT;
}

// In the optional joint walk, an interaction contributes one edge in each
// direction. Count incoming user links before filling the item rows.
perdif_status perdif_model_bipartite(perdif_model **out, const perdif_model *items,
                                     size_t users, const perdif_items *histories,
                                     double alpha) {
    if (!out)
        return PERDIF_INVALID_ARGUMENT;
    *out = NULL;
    if (!items || !users || !histories || !(alpha >= 0 && alpha <= 1) ||
        users >= SIZE_MAX / sizeof(uint64_t) - items->n)
        return PERDIF_INVALID_ARGUMENT;

    size_t n = items->n, nnz = items->offsets[n];
    size_t *degree = calloc(n, sizeof(*degree));
    size_t *cursor = calloc(n, sizeof(*cursor));
    perdif_status status = PERDIF_INVALID_ARGUMENT;
    if (!degree || !cursor) {
        status = PERDIF_OUT_OF_MEMORY;
        goto done;
    }
    for (size_t u = 0; u < users; ++u) {
        perdif_items h = histories[u];
        if (h.count > n || (h.count && !h.ids) ||
            h.count > (SIZE_MAX / sizeof(double) - nnz) / 2)
            goto done;
        nnz += 2 * h.count;
        for (size_t j = 0; j < h.count; ++j) {
            uint64_t i = h.ids[j];
            if (i >= n || cursor[i] == u + 1)
                goto done;
            cursor[i] = u + 1; // Mark duplicates within this user.
            ++degree[i];
        }
    }

    perdif_model *m = allocate_model(users + n, nnz);
    if (!m) {
        status = PERDIF_OUT_OF_MEMORY;
        goto done;
    }
    for (size_t u = 0; u < users; ++u) {
        m->offsets[u + 1] = m->offsets[u] + histories[u].count;
        m->stay[u] = histories[u].count ? 1.0 - alpha : 1.0;
    }
    for (size_t i = 0; i < n; ++i) {
        cursor[i] = m->offsets[users + i];
        size_t dest = cursor[i] + degree[i];
        for (size_t j = items->offsets[i]; j < items->offsets[i + 1]; ++j) {
            m->columns[dest] = users + items->columns[j];
            m->weights[dest++] = (1.0 - alpha) * items->weights[j];
        }
        m->offsets[users + i + 1] = dest;
        m->stay[users + i] = (1.0 - alpha) * items->stay[i] + (degree[i] ? 0.0 : alpha);
    }
    for (size_t u = 0; u < users; ++u) {
        perdif_items h = histories[u];
        for (size_t j = 0; j < h.count; ++j) {
            size_t i = h.ids[j], a = m->offsets[u] + j, b = cursor[i]++;
            m->columns[a] = users + i;
            m->weights[a] = alpha / h.count;
            m->columns[b] = u;
            m->weights[b] = alpha / degree[i];
        }
    }
    *out = m;
    status = PERDIF_OK;

done:
    free(degree);
    free(cursor);
    return status;
}

// Scatter x across outgoing edges. This computes P' x without transposing P.
void pd_advance(const perdif_model *m, const double *x, double *y) {
    memset(y, 0, m->n * sizeof(*y));
    for (size_t i = 0; i < m->n; ++i) {
        if (!x[i])
            continue;
        for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j)
            y[m->columns[j]] += x[i] * m->weights[j];
    }
    for (size_t i = 0; i < m->n; ++i)
        y[i] += x[i] * m->stay[i];
}
