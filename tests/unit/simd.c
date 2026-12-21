// Compare every available eight-lane implementation to a scalar scatter.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "diffusion/simd.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 7, E = 11, LANES = 8 };

static void check(pd_simd backend, size_t bytes) {
    // Nonadjacent duplicate edges, a self-loop, odd degrees and an isolated node.
    uint64_t offsets[N + 1] = {0, 4, 7, 8, 11, 11, 11, 11};
    uint64_t ids[E] = {2, 1, 0, 2, 5, 4, 3, 4, 4, 5, 2};
    double weights[E] = {.1, .2, .2, .4, .25, .125, .375, .3, .1, .4, .5};
    double stay[N] = {.1, .25, .7, 0, 1, 1, 1};
    uint64_t incoming[N + 1] = {0};
    double transposed[E];
    pd_incoming in = {.offsets = incoming, .sources = malloc(E * bytes), .weights = transposed};
    perdif_model m = {.n = N, .id_bytes = bytes, .offsets = offsets, .columns = malloc(E * bytes),
                      .weights = weights, .stay = stay, .incoming = &in};
    assert(in.sources && m.columns);
    for (size_t j = 0; j < E; ++j)
        pd_store_id(m.columns, j, bytes, ids[j]);
    for (size_t dst = 0; dst < N; ++dst) {
        size_t pos = incoming[dst];
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                if (ids[j] == dst) {
                    pd_store_id(in.sources, pos, bytes, i);
                    transposed[pos++] = weights[j];
                }
            }
        }
        incoming[dst + 1] = pos;
    }
    assert(incoming[N] == E);

    // Offset both pointers by a double. Exercise every possible single
    // active lane, followed by a dense step and an entirely inactive step.
    _Alignas(64) double inputs[N * LANES + 2], outputs[N * LANES + 2];
    double *x = inputs + 1, *y = outputs + 1;
    for (size_t active = 0; active <= LANES + 1; ++active) {
        double expected[N * LANES] = {0};
        for (size_t l = 0; l < LANES; ++l) {
            for (size_t i = 0; i < N; ++i) {
                double v = active == l || active == LANES ? (i + 1) * (l + 3) / 91.0 : -0.0;
                x[LANES * i + l] = v;
                for (size_t j = offsets[i]; j < offsets[i + 1]; ++j)
                    expected[LANES * ids[j] + l] += v * weights[j];
            }
            for (size_t i = 0; i < N; ++i)
                expected[LANES * i + l] += x[LANES * i + l] * stay[i];
        }
        for (int pull = 0; pull <= 1; ++pull) {
            for (size_t j = 0; j < N * LANES + 2; ++j)
                outputs[j] = -1;
            if (pull)
                pd_simd_pull(backend, &m, x, y);
            else
                pd_simd_push(backend, &m, x, y);
            assert(outputs[0] == -1 && outputs[N * LANES + 1] == -1);
            for (size_t j = 0; j < N * LANES; ++j)
                assert(fabs(y[j] - expected[j]) < 1e-15);
        }
    }
    free(in.sources);
    free(m.columns);
}

int main(void) {
    assert(pd_simd_supported(PD_SIMD_NONE));
    assert(!pd_simd_supported((pd_simd)-1));
    assert(!strcmp(pd_simd_name(PD_SIMD_NONE), "portable"));
    pd_simd best = PD_SIMD_NONE;
    for (int k = PD_SIMD_NEON; k <= PD_SIMD_AVX512; ++k) {
        pd_simd backend = (pd_simd)k;
        if (pd_simd_supported(backend)) {
            check(backend, 2);
            check(backend, 4);
            check(backend, 8);
            printf("Verified %s push and pull.\n", pd_simd_name(backend));
            best = backend;
        }
    }
    assert(pd_simd_best() == best);
#ifdef PERDIF_DISABLE_SIMD
    assert(best == PD_SIMD_NONE);
#endif
    return 0;
}
