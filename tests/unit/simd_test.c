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

#ifdef PD_TEST_SIMDE
// Compile these kernels alone. Emulation never overrides a CPU capability
// check in the native library and cannot satisfy a request for a native ISA.
#define SIMDE_NO_NATIVE
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx512.h>
#define PD_X86(isa)
#include "diffusion/simd_x86.h"
#endif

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
#ifdef PD_TEST_SIMDE
            if (backend == PD_SIMD_AVX2)
                avx2_step(&m, x, y, pull);
            else
                avx512_step(&m, x, y, pull);
#else
            if (pull)
                pd_simd_pull(backend, &m, x, y);
            else
                pd_simd_push(backend, &m, x, y);
#endif
            assert(outputs[0] == -1 && outputs[N * LANES + 1] == -1);
            for (size_t j = 0; j < N * LANES; ++j)
                assert(fabs(y[j] - expected[j]) < 1e-15);
        }
    }
    free(in.sources);
    free(m.columns);
}

static void check_backend(pd_simd backend) {
    check(backend, 2);
    check(backend, 4);
    check(backend, 8);
}

int main(int argc, char **argv) {
#ifdef PD_TEST_SIMDE
    if (argc != 1) {
        fprintf(stderr, "%s accepts no native ISA requests in emulation mode.\n", argv[0]);
        return EXIT_FAILURE;
    }
    check_backend(PD_SIMD_AVX2);
    check_backend(PD_SIMD_AVX512);
    puts("SIMDe verified AVX2 and AVX-512F push and pull in software.");
#else
    assert(pd_simd_supported(PD_SIMD_NONE));
    assert(!pd_simd_supported((pd_simd)-1));
    assert(!strcmp(pd_simd_name(PD_SIMD_NONE), "portable"));
    const char *verified[PD_SIMD_AVX512];
    int count = 0;
    pd_simd best = PD_SIMD_NONE;
    for (int k = PD_SIMD_NEON; k <= PD_SIMD_AVX512; ++k) {
        pd_simd backend = (pd_simd)k;
        if (pd_simd_supported(backend)) {
            check_backend(backend);
            verified[count++] = pd_simd_name(backend);
            printf("Verified %s push and pull.\n", pd_simd_name(backend));
            best = backend;
        }
    }
    assert(pd_simd_best() == best);
#ifdef PERDIF_DISABLE_SIMD
    assert(best == PD_SIMD_NONE);
#endif
    // Per-ISA CI jobs must fail if the runner or build silently drops an ISA.
    for (int i = 1; i < argc; ++i) {
        int j = 0;
        while (j < count && strcmp(argv[i], verified[j]))
            ++j;
        if (j == count) {
            fprintf(stderr, "Required native SIMD backend was not exercised: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
#endif
    return 0;
}
