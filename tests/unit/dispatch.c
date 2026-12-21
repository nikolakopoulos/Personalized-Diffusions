// Verify the actual step dispatch, including choices with identical scores.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <string.h>

// A private copy of the selector calls recording functions at the boundary
// where it would enter native code. Rename every external definition so the
// installed library and this test can be linked statically or dynamically.
#define pd_advance observed_advance
#define pd_advance_block observed_block
#define pd_advance_kernel observed_kernel
#define pd_step observed_step
#define pd_simd_push record_push
#define pd_simd_pull record_pull
#include "diffusion/propagate.c"

enum route { PORTABLE, PUSH, PULL };
static enum route observed;

void record_push(pd_simd backend, const perdif_model *m, const double *x, double *y) {
    assert(observed == PORTABLE && backend == PD_SIMD_NEON && m && x && y);
    observed = PUSH;
}

void record_pull(pd_simd backend, const perdif_model *m, const double *x, double *y) {
    assert(observed == PORTABLE && backend == PD_SIMD_NEON && m && x && y);
    observed = PULL;
}

static perdif_workspace *workspace(size_t nodes, size_t width, perdif_kernel push,
                                   perdif_kernel pull) {
    perdif_workspace *w;
    assert(perdif_workspace_create_ex(&w, nodes, 1, width, push, pull) == PERDIF_OK);
    return w;
}

static void check_policy(void) {
    const perdif_kernel automatic = PERDIF_KERNEL_AUTO;
    const char *name = perdif_sparse_backend();
    pd_simd native = !strcmp(name, "neon") ? PD_SIMD_NEON :
                     !strcmp(name, "avx2") ? PD_SIMD_AVX2 :
                     !strcmp(name, "avx512") ? PD_SIMD_AVX512 : PD_SIMD_NONE;
    assert(native != PD_SIMD_NONE || !strcmp(name, "portable"));

    perdif_workspace *w = workspace(1, 0, automatic, automatic);
    assert(w->adaptive && w->capacity == 16);
    for (size_t n = 1; n <= 16; ++n)
        assert(pd_lanes(w, n) == (n == 1 ? 1 : n <= 4 ? 4 : n <= 8 ? 8 : 16));
    perdif_workspace_free(w);

    for (size_t n = 4095; n <= 4096; ++n) {
        w = workspace(n, 0, automatic, automatic);
        int eligible = native == PD_SIMD_NEON && n == 4096;
        assert(w->adaptive && w->capacity == 8);
        assert(w->sparse_only == eligible);
        assert(w->push == (eligible ? native : PD_SIMD_NONE) && w->pull == PD_SIMD_NONE);
        perdif_workspace_free(w);
    }
    // When intrinsics are disabled, both native requests must fall back.
    w = workspace(4096, 8, PERDIF_KERNEL_NATIVE, PERDIF_KERNEL_PORTABLE);
    assert(!w->adaptive && pd_lanes(w, 1) == 1 && pd_lanes(w, 2) == 8);
    assert(!w->sparse_only && w->push == native && w->pull == PD_SIMD_NONE);
    perdif_workspace_free(w);
    w = workspace(4096, 8, PERDIF_KERNEL_PORTABLE, PERDIF_KERNEL_NATIVE);
    assert(!w->sparse_only && w->push == PD_SIMD_NONE && w->pull == native);
    perdif_workspace_free(w);
}

enum { N = 4096 };
static double x[N * MAX_WIDTH], y[N * MAX_WIDTH];

static void expect(const perdif_model *m, const perdif_workspace *w, size_t width, enum route path) {
    observed = PORTABLE;
    y[0] = -1;
    observed_step(m, w, width, x, y);
    assert(observed == path);
    if (path == PORTABLE)
        assert(!memcmp(x, y, N * width * sizeof(*x))); // Identity graph.
}

static void check_dispatch(void) {
    uint64_t ids[N + 1];
    double weights[N];
    for (size_t i = 0; i < N; ++i) {
        ids[i] = i;
        weights[i] = 1;
    }
    ids[N] = N;
    perdif_model *m;
    assert(perdif_model_create_ex(&m, N, N, ids, ids, weights, PERDIF_TRAVERSAL_AUTO) == PERDIF_OK);
    assert(m->incoming->samples == 64);

    // Emulate the NEON policy on every host. Fill whole bins to control the
    // active sample count independently of the chosen offset within each bin.
    perdif_workspace w = {.push = PD_SIMD_NEON, .sparse_only = 1};
    for (size_t i = 0; i < 16 * 64; ++i)
        x[i * WIDTH + 7] = 1;
    expect(m, &w, 8, PUSH);
    for (size_t i = 16 * 64; i < 17 * 64; ++i)
        x[i * WIDTH + 7] = 1;
    expect(m, &w, 8, PORTABLE);
    w.sparse_only = 0;
    expect(m, &w, 8, PUSH);

    // A periodic frontier can hit many edge samples but few row samples.
    // Change direction at 48 of 64 active edges, even for one active lane.
    memset(x, 0, sizeof(x));
    w.sparse_only = 1;
    w.pull = PD_SIMD_NEON;
    for (size_t i = 0; i < 47; ++i)
        x[m->incoming->source[i] * WIDTH + 3] = 1;
    expect(m, &w, 8, PUSH);
    x[m->incoming->source[47] * WIDTH + 3] = 1;
    expect(m, &w, 8, PULL);
    w.pull = PD_SIMD_NONE;
    expect(m, &w, 8, PORTABLE);
    w.pull = PD_SIMD_NEON;
    expect(m, &w, 1, PORTABLE);
    expect(m, &w, 4, PORTABLE);
    expect(m, &w, 16, PORTABLE);
    perdif_model_free(m);
}

int main(void) {
    check_policy();
    check_dispatch();
    return 0;
}
