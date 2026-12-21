// Reusable single-item responses. No user data or scratch survives creation.
#include "diffusion/internal.h"

#include <stdlib.h>
#include <string.h>

static int compare_ids(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

void perdif_walk_tile_free(perdif_walk_tile *tile) {
    if (tile) {
        free(tile->responses);
        free(tile->ids);
        free(tile);
    }
}

// Walk distinct seeds together, then store each seed contiguously for the
// many gathers on different test candidate sets. Step zero is implicit.
static void populate(perdif_walk_tile *tile, perdif_workspace *w) {
    size_t n = w->nodes, k = w->k;
    for (size_t start = 0; start < tile->count; start += w->capacity) {
        size_t lanes = tile->count - start < w->capacity ? tile->count - start : w->capacity;
        size_t width = pd_lanes(w, lanes);
        double *x = w->state, *y = x + width * n;
        memset(x, 0, width * n * sizeof(*x));
        for (size_t l = 0; l < lanes; ++l)
            x[width * tile->ids[start + l] + l] = 1;
        for (size_t t = 0; t < k; ++t) {
            pd_step(tile->model, w, width, x, y);
            for (size_t l = 0; l < lanes; ++l) {
                double *row = tile->responses + ((start + l) * k + t) * n;
                for (size_t i = 0; i < n; ++i)
                    row[i] = y[width * i + l];
            }
            double *swap = x;
            x = y;
            y = swap;
        }
    }
}

perdif_status perdif_walk_tile_create(perdif_walk_tile **out, const perdif_model *m,
                                      perdif_workspace *w, perdif_items items) {
    if (!out)
        return PERDIF_INVALID_ARGUMENT;
    *out = NULL;
    if (!m || !w || !w->k || w->nodes != m->n || !items.count || !items.ids ||
        items.count > m->n || items.count > SIZE_MAX / sizeof(double) / m->n / w->k)
        return PERDIF_INVALID_ARGUMENT;
    perdif_walk_tile *tile = calloc(1, sizeof(*tile));
    if (!tile)
        return PERDIF_OUT_OF_MEMORY;
    tile->ids = malloc(items.count * sizeof(*tile->ids));
    if (!tile->ids) {
        perdif_walk_tile_free(tile);
        return PERDIF_OUT_OF_MEMORY;
    }
    memcpy(tile->ids, items.ids, items.count * sizeof(*tile->ids));
    qsort(tile->ids, items.count, sizeof(*tile->ids), compare_ids);
    for (size_t i = 0; i < items.count; ++i) {
        if (tile->ids[i] >= m->n || (i && tile->ids[i] == tile->ids[i - 1])) {
            perdif_walk_tile_free(tile);
            return PERDIF_INVALID_ARGUMENT;
        }
    }
    tile->responses = malloc(items.count * w->k * m->n * sizeof(double));
    if (!tile->responses) {
        perdif_walk_tile_free(tile);
        return PERDIF_OUT_OF_MEMORY;
    }
    tile->model = m;
    tile->k = w->k;
    tile->count = items.count;
    populate(tile, w);
    *out = tile;
    return PERDIF_OK;
}

perdif_status pd_tile_score(const perdif_walk_tile *tile, uint64_t seed, perdif_items candidates,
                            const double *theta, double *scores) {
    const uint64_t *id = bsearch(&seed, tile->ids, tile->count, sizeof(seed), compare_ids);
    if (!id || !pd_valid_theta(tile->k, theta))
        return PERDIF_INVALID_ARGUMENT;
    const size_t n = tile->model->n;
    const double *row = tile->responses + (id - tile->ids) * tile->k * n;
    for (size_t i = 0; i < candidates.count; ++i)
        scores[i] = candidates.ids[i] == seed ? theta[0] : 0;
    for (size_t t = 1; t <= tile->k; ++t, row += n) {
        if (theta[t] == 0)
            continue;
        for (size_t i = 0; i < candidates.count; ++i)
            scores[i] += theta[t] * row[candidates.ids[i]];
    }
    return PERDIF_OK;
}
