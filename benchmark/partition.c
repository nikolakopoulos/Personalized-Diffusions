/* Benchmark-only layouts. Each destination sees the original sequence of
 * sources, including parallel edges. Only the visitation order across rows
 * changes, and every layout applies the diagonal correction last. */
#include "partition.h"

#include <stdlib.h>
#include <string.h>

enum { LANES = 8 };

typedef struct {
    uint32_t src, dst;
    double weight;
} edge;

struct pd_partition {
    const perdif_model *model;
    size_t rows, bytes;
    edge *edges;
    uint32_t *order;
};

void pd_partition_free(pd_partition *p) {
    if (p) {
        free(p->edges);
        free(p->order);
        free(p);
    }
}

size_t pd_partition_bytes(const pd_partition *p) {
    return p ? p->bytes : 0;
}

// Each block occupies the same interval of edge positions as in the
// transpose. Only the order inside that interval changes.
static void by_destination(pd_partition *p, size_t *cursor) {
    const perdif_model *m = p->model;
    for (size_t i = 0; i < m->n; i += p->rows)
        cursor[i / p->rows] = m->incoming->offsets[i];
    for (size_t src = 0; src < m->n; ++src) {
        for (size_t j = m->offsets[src]; j < m->offsets[src + 1]; ++j) {
            uint32_t dst = (uint32_t)pd_id(m->columns, j, m->id_bytes);
            size_t pos = cursor[dst / p->rows]++;
            p->edges[pos] = (edge){(uint32_t)src, dst, m->weights[j]};
        }
    }
}

static int compare_bands(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

// Stable counting sort of one incoming block by source band. Reuse a single
// histogram for all blocks. For very sparse graphs sort only occupied bands
// so even a one-row block does not require scanning a square grid of tiles.
static void by_tile(pd_partition *p, size_t bands, size_t *cursor, size_t *occupied) {
    const perdif_model *m = p->model;
    const pd_incoming *in = m->incoming;
    for (size_t first = 0; first < m->n; first += p->rows) {
        size_t end = first + p->rows < m->n ? first + p->rows : m->n;
        size_t used = 0, start = in->offsets[first];
        for (size_t j = start; j < in->offsets[end]; ++j) {
            size_t band = pd_id(in->sources, j, m->id_bytes) / p->rows;
            if (cursor[band]++ == 0)
                occupied[used++] = band;
        }
        int sparse = used < bands / 8;
        if (sparse)
            qsort(occupied, used, sizeof(*occupied), compare_bands);
        for (size_t i = 0; i < (sparse ? used : bands); ++i) {
            size_t band = sparse ? occupied[i] : i, count = cursor[band];
            if (count) {
                cursor[band] = start;
                start += count;
            }
        }
        for (size_t dst = first; dst < end; ++dst) {
            for (size_t j = in->offsets[dst]; j < in->offsets[dst + 1]; ++j) {
                uint32_t src = (uint32_t)pd_id(in->sources, j, m->id_bytes);
                size_t pos = cursor[src / p->rows]++;
                p->edges[pos] = (edge){src, (uint32_t)dst, in->weights[j]};
            }
        }
        for (size_t i = 0; i < used; ++i)
            cursor[occupied[i]] = 0;
    }
}

typedef struct {
    uint32_t first_source, dst;
} row_key;

static int compare_rows(const void *a, const void *b) {
    const row_key *x = a, *y = b;
    if (x->first_source != y->first_source)
        return x->first_source < y->first_source ? -1 : 1;
    return (x->dst > y->dst) - (x->dst < y->dst);
}

// Keep the transpose intact and permute only the order of destination visits.
static int by_first_source(pd_partition *p) {
    const perdif_model *m = p->model;
    const pd_incoming *in = m->incoming;
    row_key *keys = malloc(p->rows * sizeof(*keys));
    if (!keys)
        return 0;
    for (size_t i = 0; i < m->n; i += p->rows) {
        size_t count = m->n - i < p->rows ? m->n - i : p->rows;
        for (size_t k = 0; k < count; ++k) {
            size_t dst = i + k, j = in->offsets[dst];
            uint32_t src = j == in->offsets[dst + 1]
                           ? UINT32_MAX : (uint32_t)pd_id(in->sources, j, m->id_bytes);
            keys[k] = (row_key){src, (uint32_t)dst};
        }
        qsort(keys, count, sizeof(*keys), compare_rows);
        for (size_t k = 0; k < count; ++k)
            p->order[i + k] = keys[k].dst;
    }
    free(keys);
    return 1;
}

pd_partition *pd_partition_create(const perdif_model *m, pd_partition_kind kind, size_t block_rows) {
    if (!m || !m->n || m->n - 1 > UINT32_MAX || !block_rows || (unsigned)kind > PD_REORDERED ||
        m->n > SIZE_MAX / LANES / sizeof(double))
        return NULL;
    size_t nnz = m->offsets[m->n];
    if (nnz && !m->incoming)
        return NULL;
    pd_partition *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    p->model = m;
    p->rows = block_rows < m->n ? block_rows : m->n;
    p->bytes = sizeof(*p);
    if (!nnz)
        return p;
    if (kind == PD_REORDERED) {
        p->bytes += m->n * sizeof(*p->order);
        p->order = malloc(m->n * sizeof(*p->order));
        if (!p->order || !by_first_source(p))
            goto fail;
    } else {
        if (nnz > (SIZE_MAX - p->bytes) / sizeof(edge))
            goto fail;
        p->bytes += nnz * sizeof(edge);
        p->edges = malloc(nnz * sizeof(edge));
        size_t bands = 1 + (m->n - 1) / p->rows;
        size_t *cursor = calloc(bands, sizeof(*cursor));
        size_t *occupied = kind == PD_TILED ? malloc(bands * sizeof(*occupied)) : NULL;
        if (!p->edges || !cursor || (kind == PD_TILED && !occupied)) {
            free(cursor);
            free(occupied);
            goto fail;
        }
        if (kind == PD_TILED)
            by_tile(p, bands, cursor, occupied);
        else
            by_destination(p, cursor);
        free(occupied);
        free(cursor);
    }
    return p;

fail:
    pd_partition_free(p);
    return NULL;
}

static void reordered_pull(const pd_partition *p, const double *restrict x, double *restrict y) {
    const perdif_model *m = p->model;
    const pd_incoming *in = m->incoming;
    for (size_t k = 0; k < m->n; ++k) {
        size_t i = p->order[k];
        double sum[LANES] = {0};
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (size_t j = in->offsets[i]; j < in->offsets[i + 1]; ++j) {
            const double *src = x + LANES * pd_id(in->sources, j, m->id_bytes);
            for (size_t l = 0; l < LANES; ++l)
                sum[l] += src[l] * in->weights[j];
        }
        for (size_t l = 0; l < LANES; ++l)
            y[LANES * i + l] = sum[l] + x[LANES * i + l] * m->stay[i];
    }
}

void pd_partition_step(const pd_partition *p, const double *restrict x, double *restrict y) {
    const perdif_model *m = p->model;
    if (p->order) {
        reordered_pull(p, x, y);
    } else if (p->edges) {
        for (size_t first = 0; first < m->n; first += p->rows) {
            size_t end = first + p->rows < m->n ? first + p->rows : m->n;
            memset(y + LANES * first, 0, (end - first) * LANES * sizeof(*y));
            for (size_t j = m->incoming->offsets[first]; j < m->incoming->offsets[end]; ++j) {
                const edge *e = p->edges + j;
                const double *src = x + LANES * (size_t)e->src;
                double *dst = y + LANES * (size_t)e->dst;
                for (size_t l = 0; l < LANES; ++l)
                    dst[l] += src[l] * e->weight;
            }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (size_t i = first; i < end; ++i)
                for (size_t l = 0; l < LANES; ++l)
                    y[LANES * i + l] += x[LANES * i + l] * m->stay[i];
        }
    } else {
        memcpy(y, x, LANES * m->n * sizeof(*x));
    }
}
