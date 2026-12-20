/* Euclidean simplex projection for PerDif's projected-gradient solver. */
#include "optimization/projection.h"

#include <float.h>
#include <math.h>

#if !defined(PERDIF_DISABLE_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define PD_NEON
#elif !defined(PERDIF_DISABLE_SIMD) && defined(__SSE2__)
#include <emmintrin.h>
#define PD_SSE2
#endif

const char *pd_projection_backend(void) {
#if defined(PD_NEON)
    return "neon";
#elif defined(PD_SSE2)
    return "sse2";
#else
    return "portable";
#endif
}

// Translate by the maximum before summing to preserve precision for large
// gradient steps. Only independent operations and maxima use explicit SIMD.
static double maximum(const double *x, int n, int vectorize) {
    double result = x[0];
    int j = 1;
#if defined(PD_NEON)
    if (vectorize) {
        float64x2_t m = vld1q_f64(x);
        for (j = 2; j < n - 1; j += 2)
            m = vmaxq_f64(m, vld1q_f64(x + j));
        result = vmaxvq_f64(m);
    }
#elif defined(PD_SSE2)
    if (vectorize) {
        __m128d m = _mm_loadu_pd(x);
        for (j = 2; j < n - 1; j += 2)
            m = _mm_max_pd(m, _mm_loadu_pd(x + j));
        result = _mm_cvtsd_f64(_mm_max_sd(m, _mm_unpackhi_pd(m, m)));
    }
#else
    (void)vectorize;
#endif
    for (; j < n; ++j)
        if (x[j] > result)
            result = x[j];
    return result;
}

// Remove coordinates below the threshold and recompute on the remaining
// set. The threshold can only increase. Preserve the original sum order.
static double baseline_threshold(const double *x, int n) {
    double threshold = -1.0;
    int previous = 0;
    for (;;) {
        double sum = 0.0;
        int active = 0;
        for (int j = 0; j < n; ++j) {
            const int keep = x[j] > threshold;
            sum += keep ? x[j] : 0.0;
            active += keep;
        }
        if (!active || (previous && active >= previous))
            return threshold;
        threshold = (sum - 1.0) / active;
        previous = active;
    }
}

// Sum a nonempty proposed support in ascending coordinate order.
static double proposed_threshold(const double *x, uint32_t mask) {
    double sum = 0.0;
    int active = 0;
#if defined(__GNUC__) || defined(__clang__)
    for (; mask; mask &= mask - 1) {
        sum += x[__builtin_ctz(mask)];
        ++active;
    }
#else
    for (int j = 0; mask; ++j, mask >>= 1)
        if (mask & 1u) {
            sum += x[j];
            ++active;
        }
#endif
    return (sum - 1.0) / active;
}

// Near a tie, the reference search can round its last threshold differently.
// The translated active entries lie in [-1, 0] and at most 30 enter the sum.
// Reject a proposal within a conservative rounding margin of any coordinate.
static uint32_t support(const double *x, int n, double threshold, int verify) {
    uint32_t mask = 0;
    int near = 0;
    for (int j = 0; j < n; ++j) {
        mask |= (uint32_t)(x[j] > threshold) << j;
        if (verify)
            near |= fabs(x[j] - threshold) <= 64 * DBL_EPSILON;
    }
    return near ? 0 : mask;
}

static double normalize(double *restrict x, const double *restrict prev, int n,
                        double sum, int vectorize) {
    double change = 0.0;
    int j = 0;
#if defined(PD_NEON)
    if (vectorize) {
        const float64x2_t divisor = vdupq_n_f64(sum);
        float64x2_t delta = vdupq_n_f64(0.0);
        for (; j < n - 1; j += 2) {
            float64x2_t p = vdivq_f64(vld1q_f64(x + j), divisor);
            vst1q_f64(x + j, p);
            delta = vmaxq_f64(delta, vabdq_f64(p, vld1q_f64(prev + j)));
        }
        change = vmaxvq_f64(delta);
    }
#elif defined(PD_SSE2)
    if (vectorize) {
        const __m128d divisor = _mm_set1_pd(sum);
        __m128d delta = _mm_setzero_pd();
        for (; j < n - 1; j += 2) {
            __m128d p = _mm_div_pd(_mm_loadu_pd(x + j), divisor);
            _mm_storeu_pd(x + j, p);
            __m128d d = _mm_sub_pd(p, _mm_loadu_pd(prev + j));
            delta = _mm_max_pd(delta, _mm_andnot_pd(_mm_set1_pd(-0.0), d));
        }
        change = _mm_cvtsd_f64(_mm_max_sd(delta, _mm_unpackhi_pd(delta, delta)));
    }
#else
    (void)vectorize;
#endif
    for (; j < n; ++j) {
        x[j] /= sum;
        const double diff = fabs(x[j] - prev[j]);
        if (diff > change)
            change = diff;
    }
    return change;
}

// Specialize the hot loops for the two constant profile sizes below.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline double project(double *restrict x, const double *restrict prev, int n,
                             perdif_projection mode, int *reused, uint32_t *mask) {
    const int track = mode != PERDIF_PROJECTION_BASELINE;
    const int vectorize = mode == PERDIF_PROJECTION_AUTO;
    const double shift = maximum(x, n, vectorize);
    for (int j = 0; j < n; ++j)
        x[j] -= shift;

    // A proposed mask is valid only if its threshold selects exactly that
    // set, including the strict inequality at ties. Never infer it from the
    // floored, normalized coefficients in prev.
    *reused = 0;
    double threshold = -1.0;
    if (track && *mask && !(*mask >> n)) {
        threshold = proposed_threshold(x, *mask);
        *reused = threshold >= -1.0 && support(x, n, threshold, 1) == *mask;
    }
    if (!*reused) {
        threshold = baseline_threshold(x, n);
        *mask = track ? support(x, n, threshold, 0) : 0;
    }

    // Retain the original floor for inactive coefficients, then renormalize.
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        x[j] = x[j] > threshold ? x[j] - threshold : 1e-10;
        sum += x[j];
    }
    return normalize(x, prev, n, sum, vectorize);
}

double pd_project(double *restrict x, const double *restrict prev, int n,
                  perdif_projection mode, int *reused, uint32_t *mask) {
    // Only these two dimensions participate in mask operations.
    if (mode != PERDIF_PROJECTION_BASELINE) {
        if (n == 15)
            return project(x, prev, 15, mode, reused, mask);
        if (n == 30)
            return project(x, prev, 30, mode, reused, mask);
    }
    return project(x, prev, n, PERDIF_PROJECTION_BASELINE, reused, mask);
}
