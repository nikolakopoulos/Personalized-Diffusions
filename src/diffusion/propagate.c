/* Scalar and eight-lane sparse multiplication by the transposed transition. */
#include "diffusion/internal.h"

#include <string.h>

// Dispatch once per step. With a constant endpoint size, each pd_id becomes
// one typed load. Other C11 compilers can perform the same inlining.
#if defined(__GNUC__) || defined(__clang__)
#define PD_KERNEL static inline __attribute__((always_inline))
#else
#define PD_KERNEL static inline
#endif

static int active_row(const double *row) {
    int active = 0;
    for (size_t l = 0; l < WIDTH; ++l)
        active |= row[l] != 0;
    return active;
}

static int use_pull(const pd_incoming *in, const double *x) {
    if (!in)
        return 0;
    size_t active = 0;
    for (size_t s = 0; s < in->samples; ++s)
        active += active_row(x + WIDTH * in->source[s]);
    return 4 * active >= 3 * in->samples; // Forced pull has zero samples.
}

// Gather one row at a time. Unrolling exposes the next independent source
// load while keeping the original addition order, including parallel edges.
PD_KERNEL void pull(const perdif_model *m, size_t bytes, const double *restrict x,
                    double *restrict y) {
    const pd_incoming *in = m->incoming;
    const double *src = x;
    for (size_t i = 0; i < m->n; ++i, src += WIDTH, y += WIDTH) {
        double sum[WIDTH] = {0};
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
        for (size_t j = in->offsets[i]; j < in->offsets[i + 1]; ++j) {
            const double *row = x + WIDTH * pd_id(in->sources, j, bytes);
            double weight = in->weights[j];
            for (size_t l = 0; l < WIDTH; ++l)
                sum[l] += row[l] * weight;
        }
        for (size_t l = 0; l < WIDTH; ++l)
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
        if (lanes == 1 ? !row[0] : !active_row(row))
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

void pd_advance_block(const perdif_model *m, size_t width, const double *x, double *y) {
    if (width == 1) {
        pd_advance(m, x, y);
    } else if (use_pull(m->incoming, x)) {
        if (m->id_bytes == sizeof(uint16_t))
            pull(m, sizeof(uint16_t), x, y);
        else if (m->id_bytes == sizeof(uint32_t))
            pull(m, sizeof(uint32_t), x, y);
        else
            pull(m, sizeof(uint64_t), x, y);
    } else {
        push(m, WIDTH, x, y);
        // Apply the diagonal last. Keep SIMD within the eight adjacent
        // lanes of a row, avoiding cross-row gathers and shuffles.
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (size_t i = 0; i < m->n; ++i) {
            double stay = m->stay[i];
            for (size_t l = 0; l < WIDTH; ++l)
                y[WIDTH * i + l] += x[WIDTH * i + l] * stay;
        }
    }
}
