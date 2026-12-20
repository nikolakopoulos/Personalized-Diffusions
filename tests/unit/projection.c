/* Test the private simplex projector even in release builds. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "optimization/projection.h"

enum { CAPACITY = 64 };

// Compare with a clean full search. Exercise unaligned loads, the odd tail
// and the maximum-coordinate stopping test as well as the projected vector.
static int compare(const double *input, double *prev, int n, perdif_projection mode,
                   uint32_t *mask) {
    double reference[CAPACITY], storage[CAPACITY + 2];
    double *x = storage + 1;
    storage[0] = x[n] = 1e300;
    memcpy(x, input, n * sizeof(double));
    memcpy(reference, input, n * sizeof(double));

    uint32_t ignored = UINT32_MAX;
    int reused = -1;
    double expected = pd_project(reference, prev, n, PERDIF_PROJECTION_BASELINE,
                                 &reused, &ignored);
    assert(!reused && !ignored);
    double change = pd_project(x, prev, n, mode, &reused, mask);
    assert(storage[0] == 1e300 && x[n] == 1e300);
    assert(change == expected && (reused == 0 || reused == 1));
    double sum = 0.0, largest = 0.0;
    for (int j = 0; j < n; ++j) {
        assert(x[j] == reference[j] && isfinite(x[j]) && x[j] > 0);
        sum += x[j];
        largest = fmax(largest, fabs(x[j] - prev[j]));
    }
    assert(fabs(sum - 1.0) < 1e-13 && change == largest);
    memcpy(prev, x, n * sizeof(double));
    return reused;
}

static void check_profiles(int n, perdif_projection mode) {
    uint32_t mask = 0;
    double x[CAPACITY] = {0}, prev[CAPACITY] = {0};
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == (UINT32_C(1) << n) - 1);
    assert(compare(x, prev, n, mode, &mask));

    // A stale set and an out-of-range bit must both trigger a full search.
    x[n - 1] = 2.0;
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == UINT32_C(1) << (n - 1));
    assert(compare(x, prev, n, mode, &mask));
    mask |= UINT32_C(1) << n;
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == UINT32_C(1) << (n - 1));

    // A strictly active weight can be smaller than the inactive floor.
    for (int j = 0; j < n; ++j)
        x[j] = -2.0;
    x[0] = 1.0;
    x[1] = 1e-11;
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == 3 && prev[1] < prev[2]);
    assert(compare(x, prev, n, mode, &mask));

    // The threshold is -0.5. Equality excludes the third coordinate.
    x[0] = x[1] = 0.0;
    x[2] = -0.5;
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == 3);
    x[2] = nextafter(x[2], 0.0);
    assert(!compare(x, prev, n, mode, &mask));

    // Subtracting widely separated finite values can leave -infinity.
    x[0] = -DBL_MAX;
    x[n - 1] = DBL_MAX;
    assert(!compare(x, prev, n, mode, &mask));
    assert(mask == UINT32_C(1) << (n - 1));
}

static void check_dimensions(perdif_projection mode) {
    const int sizes[] = {1, 4, 14, 15, 16, 29, 30, 31, 32, CAPACITY};
    uint32_t state = 2019;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        int n = sizes[i];
        double x[CAPACITY], prev[CAPACITY] = {0};
        uint32_t mask = UINT32_MAX;
        for (int t = 0; t < 128; ++t) {
            for (int j = 0; j < n; ++j) {
                state = state * UINT32_C(1664525) + UINT32_C(1013904223);
                x[j] = prev[j] + ldexp((double)state / UINT32_MAX - 0.5, t % 12 - 8);
            }
            int reused = compare(x, prev, n, mode, &mask);
            if (n != 15 && n != 30)
                assert(!mask && !reused);
        }
    }
}

int main(void) {
    const char *backend = pd_projection_backend();
#ifdef PERDIF_DISABLE_SIMD
    assert(strcmp(backend, "portable") == 0);
#else
    assert(strcmp(backend, "portable") == 0 || strcmp(backend, "sse2") == 0 ||
           strcmp(backend, "neon") == 0);
#endif
    const perdif_projection modes[] = {PERDIF_PROJECTION_REUSE, PERDIF_PROJECTION_AUTO};
    for (size_t i = 0; i < sizeof(modes) / sizeof(*modes); ++i) {
        check_profiles(15, modes[i]);
        check_profiles(30, modes[i]);
        check_dimensions(modes[i]);
    }
    printf("PerDif projection tests passed (%s).\n", backend);
    return 0;
}
