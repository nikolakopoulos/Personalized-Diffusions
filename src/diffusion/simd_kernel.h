// Intentionally included once per ISA from simd.c. Each defines a target,
// a name prefix and operations on a row of eight unaligned doubles.
#if !defined(PD_TARGET) || !defined(PD_NAME)
#error "Include only from a SIMD backend"
#endif

// Only independent queries occupy different SIMD lanes. Edge order and
// the final diagonal addition match the scalar walk in either direction.
PD_TARGET static inline __attribute__((always_inline))
void PD_NAME(advance)(const perdif_model *m, const double *restrict x, double *restrict y,
                      size_t bytes, int pull) {
    if (pull) {
        const pd_incoming *in = m->incoming;
        for (size_t i = 0; i < m->n; ++i) {
            PD_NAME(row) sum = {0};
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
            for (size_t j = in->offsets[i]; j < in->offsets[i + 1]; ++j) {
                size_t src = pd_id(in->sources, j, bytes);
                sum = PD_NAME(add)(sum, PD_NAME(load)(x + 8 * src), in->weights[j]);
            }
            PD_NAME(store)(y + 8 * i, PD_NAME(add)(sum, PD_NAME(load)(x + 8 * i), m->stay[i]));
        }
    } else {
        memset(y, 0, 8 * m->n * sizeof(*y));
        for (size_t i = 0; i < m->n; ++i) {
            PD_NAME(row) row = PD_NAME(load)(x + 8 * i);
            if (!PD_NAME(active)(row))
                continue;
            for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j) {
                double *dst = y + 8 * pd_id(m->columns, j, bytes);
                PD_NAME(store)(dst, PD_NAME(add)(PD_NAME(load)(dst), row, m->weights[j]));
            }
        }
        for (size_t i = 0; i < m->n; ++i) {
            // A zero source has no diagonal contribution. Keep any incoming
            // mass already scattered to it without touching the output row.
            PD_NAME(row) row = PD_NAME(load)(x + 8 * i);
            if (!PD_NAME(active)(row))
                continue;
            PD_NAME(row) sum = PD_NAME(load)(y + 8 * i);
            PD_NAME(store)(y + 8 * i, PD_NAME(add)(sum, row, m->stay[i]));
        }
    }
}

// The endpoint-size decision stays outside the hot edge loops.
PD_TARGET static void PD_NAME(step)(const perdif_model *m, const double *x, double *y, int pull) {
    if (m->id_bytes == sizeof(uint16_t))
        PD_NAME(advance)(m, x, y, sizeof(uint16_t), pull);
    else if (m->id_bytes == sizeof(uint32_t))
        PD_NAME(advance)(m, x, y, sizeof(uint32_t), pull);
    else
        PD_NAME(advance)(m, x, y, sizeof(uint64_t), pull);
}

#undef PD_NAME
#undef PD_TARGET
