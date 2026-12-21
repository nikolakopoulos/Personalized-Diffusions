/* Scalar and batched sparse multiplication by the transposed transition. */
#include "diffusion/internal.h"

#include <string.h>

// Dispatch once per step. With a constant endpoint size, each pd_id becomes
// one typed load. Other C11 compilers can perform the same inlining.
#if defined(__GNUC__) || defined(__clang__)
#define PD_KERNEL static inline __attribute__((always_inline))
#else
#define PD_KERNEL static inline
#endif

PD_KERNEL int active_row(const double *row, size_t lanes) {
    int active = 0;
    for (size_t l = 0; l < lanes; ++l)
        active |= row[l] != 0;
    return active;
}

static int use_pull(const pd_incoming *in, const double *x, size_t lanes) {
    if (!in)
        return 0;
    size_t active = 0;
    for (size_t s = 0; s < in->samples; ++s)
        active += active_row(x + lanes * in->source[s], lanes);
    return 4 * active >= 3 * in->samples; // Forced pull has zero samples.
}

// Gather one row at a time. Unrolling exposes the next independent source
// load while keeping the original addition order, including parallel edges.
PD_KERNEL void pull(const perdif_model *m, size_t lanes, size_t bytes,
                    const double *restrict x, double *restrict y) {
    const pd_incoming *in = m->incoming;
    const double *src = x;
    for (size_t i = 0; i < m->n; ++i, src += lanes, y += lanes) {
        double sum[MAX_WIDTH] = {0};
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (size_t j = in->offsets[i]; j < in->offsets[i + 1]; ++j) {
            const double *row = x + lanes * pd_id(in->sources, j, bytes);
            double weight = in->weights[j];
            for (size_t l = 0; l < lanes; ++l)
                sum[l] += row[l] * weight;
        }
        for (size_t l = 0; l < lanes; ++l)
            y[l] = sum[l] + src[l] * m->stay[i];
    }
}

// Each active source visits its destinations in CSR order. The scalar walk
// and singleton tails use the same update with one lane.
PD_KERNEL void scatter(const perdif_model *m, size_t lanes, size_t bytes,
                       const double *restrict x, double *restrict y) {
    memset(y, 0, lanes * m->n * sizeof(*y));
    for (size_t i = 0; i < m->n; ++i) {
        const double *row = x + lanes * i;
        if (lanes == 1 ? !row[0] : !active_row(row, lanes))
            continue;
        for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j) {
            double *dest = y + lanes * pd_id(m->columns, j, bytes);
            double weight = m->weights[j];
            for (size_t l = 0; l < lanes; ++l)
                dest[l] += row[l] * weight;
        }
    }
}

PD_KERNEL void push(const perdif_model *m, size_t lanes, const double *x, double *y) {
    if (m->id_bytes == sizeof(uint16_t))
        scatter(m, lanes, sizeof(uint16_t), x, y);
    else if (m->id_bytes == sizeof(uint32_t))
        scatter(m, lanes, sizeof(uint32_t), x, y);
    else
        scatter(m, lanes, sizeof(uint64_t), x, y);
}

void pd_advance(const perdif_model *m, const double *x, double *y) {
    push(m, 1, x, y);
    for (size_t i = 0; i < m->n; ++i)
        y[i] += x[i] * m->stay[i];
}

PD_KERNEL void portable_block(const perdif_model *m, size_t lanes, int gather,
                              const double *restrict x, double *restrict y) {
    if (gather) {
        if (m->id_bytes == sizeof(uint16_t))
            pull(m, lanes, sizeof(uint16_t), x, y);
        else if (m->id_bytes == sizeof(uint32_t))
            pull(m, lanes, sizeof(uint32_t), x, y);
        else
            pull(m, lanes, sizeof(uint64_t), x, y);
    } else {
        push(m, lanes, x, y);
        // Vectorize adjacent queries in a row, avoiding cross-row gathers.
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t i = 0; i < m->n; ++i) {
            double stay = m->stay[i];
            for (size_t l = 0; l < lanes; ++l)
                y[lanes * i + l] += x[lanes * i + l] * stay;
        }
    }
}

// Width and ISA dispatch stay outside all edge loops. The direction may
// change at each step, while the state layout is fixed for a whole walk.
void pd_advance_kernel(const perdif_model *m, size_t width, const double *x, double *y,
                       pd_simd push_backend, pd_simd pull_backend) {
    if (width == 1) {
        pd_advance(m, x, y);
        return;
    }
    int gather = use_pull(m->incoming, x, width);
    if (width == 4)
        portable_block(m, 4, gather, x, y);
    else if (width == MAX_WIDTH)
        portable_block(m, MAX_WIDTH, gather, x, y);
    else if (gather && pull_backend != PD_SIMD_NONE)
        pd_simd_pull(pull_backend, m, x, y);
    else if (!gather && push_backend != PD_SIMD_NONE)
        pd_simd_push(push_backend, m, x, y);
    else
        portable_block(m, WIDTH, gather, x, y);
}

void pd_advance_block(const perdif_model *m, size_t width, const double *x, double *y) {
    pd_advance_kernel(m, width, x, y, PD_SIMD_NONE, PD_SIMD_NONE);
}

void pd_step(const perdif_model *m, const perdif_workspace *w, size_t width,
             const double *x, double *y) {
    pd_simd backend = w->push;
    if (width == WIDTH && w->sparse_only) {
        // Estimate active *rows* separately from the edge-weighted direction
        // heuristic. A hot hub can dominate the latter. Stop on a dense sample.
        size_t active = 0;
        size_t bin = m->n / PD_EDGE_SAMPLES;
        for (size_t i = 0; i < PD_EDGE_SAMPLES; ++i) {
            // Vary the position within each bin to avoid sampling only the
            // same residue of periodic frontiers. Each bin has >=64 rows.
            size_t row = bin * i + (bin - PD_EDGE_SAMPLES) / 2 + (i * 37 % PD_EDGE_SAMPLES);
            active += active_row(x + WIDTH * row, WIDTH);
            if (active > PD_EDGE_SAMPLES / 4) {
                backend = PD_SIMD_NONE;
                break;
            }
        }
    }
    pd_advance_kernel(m, width, x, y, backend, w->pull);
}
