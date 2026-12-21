/* Eight-query propagation kernels. No ISA flags are required on other files. */
#include "diffusion/simd.h"

#include <assert.h>
#include <string.h>

#if !defined(PERDIF_DISABLE_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define PD_HAS_NEON
#define PD_TARGET
#define PD_NAME(op) neon_##op

typedef struct {
    float64x2_t a, b, c, d;
} neon_row;

static inline neon_row neon_load(const double *p) {
    return (neon_row){vld1q_f64(p), vld1q_f64(p + 2), vld1q_f64(p + 4), vld1q_f64(p + 6)};
}

static inline void neon_store(double *p, neon_row r) {
    vst1q_f64(p, r.a);
    vst1q_f64(p + 2, r.b);
    vst1q_f64(p + 4, r.c);
    vst1q_f64(p + 6, r.d);
}

static inline neon_row neon_add(neon_row sum, neon_row r, double w) {
    return (neon_row){vfmaq_n_f64(sum.a, r.a, w), vfmaq_n_f64(sum.b, r.b, w),
                      vfmaq_n_f64(sum.c, r.c, w), vfmaq_n_f64(sum.d, r.d, w)};
}

static inline int neon_active(neon_row r) {
    // A row is inactive iff all its bits apart from the sign bits are zero.
    uint64x2_t ab = vorrq_u64(vreinterpretq_u64_f64(r.a), vreinterpretq_u64_f64(r.b));
    uint64x2_t cd = vorrq_u64(vreinterpretq_u64_f64(r.c), vreinterpretq_u64_f64(r.d));
    return vmaxvq_u32(vreinterpretq_u32_u64(vshlq_n_u64(vorrq_u64(ab, cd), 1))) != 0;
}

#include "diffusion/simd_kernel.h"

#elif !defined(PERDIF_DISABLE_SIMD) && defined(__x86_64__) && \
      (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define PD_HAS_X86

// Generic x86 builds use separate multiply and add operations. Targeting
// AVX-512F alone must not introduce FMA rounding in an otherwise unfused build.
#if !defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
#define PD_X86(isa) __attribute__((target(isa), optimize("fp-contract=off")))
#else
#define PD_X86(isa) __attribute__((target(isa)))
#endif

#define PD_TARGET PD_X86("avx2")
#define PD_NAME(op) avx2_##op

typedef struct {
    __m256d a, b;
} avx2_row;

PD_TARGET static inline avx2_row avx2_load(const double *p) {
    return (avx2_row){_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)};
}

PD_TARGET static inline void avx2_store(double *p, avx2_row r) {
    _mm256_storeu_pd(p, r.a);
    _mm256_storeu_pd(p + 4, r.b);
}

PD_TARGET static inline avx2_row avx2_add(avx2_row sum, avx2_row r, double w) {
#if !defined(__FMA__) && defined(__clang__)
#pragma clang fp contract(off)
#endif
    __m256d v = _mm256_set1_pd(w);
    return (avx2_row){_mm256_add_pd(sum.a, _mm256_mul_pd(r.a, v)),
                      _mm256_add_pd(sum.b, _mm256_mul_pd(r.b, v))};
}

PD_TARGET static inline int avx2_active(avx2_row r) {
    __m256i bits = _mm256_castpd_si256(_mm256_or_pd(r.a, r.b));
    __m256i magnitude = _mm256_slli_epi64(bits, 1);
    return !_mm256_testz_si256(magnitude, magnitude);
}

#include "diffusion/simd_kernel.h"

#define PD_TARGET PD_X86("avx512f")
#define PD_NAME(op) avx512_##op

typedef __m512d avx512_row;

PD_TARGET static inline avx512_row avx512_load(const double *p) {
    return _mm512_loadu_pd(p);
}

PD_TARGET static inline void avx512_store(double *p, avx512_row r) {
    _mm512_storeu_pd(p, r);
}

PD_TARGET static inline avx512_row avx512_add(avx512_row sum, avx512_row r, double w) {
#if !defined(__FMA__) && defined(__clang__)
#pragma clang fp contract(off)
#endif
    return _mm512_add_pd(sum, _mm512_mul_pd(r, _mm512_set1_pd(w)));
}

PD_TARGET static inline int avx512_active(avx512_row r) {
    return _mm512_cmp_pd_mask(r, _mm512_setzero_pd(), _CMP_NEQ_UQ) != 0;
}

#include "diffusion/simd_kernel.h"
#undef PD_X86
#endif

int pd_simd_supported(pd_simd backend) {
    switch (backend) {
    case PD_SIMD_NONE:
        return 1;
#ifdef PD_HAS_NEON
    case PD_SIMD_NEON:
        return 1; // Advanced SIMD is part of this AArch64 build target.
#elif defined(PD_HAS_X86)
    case PD_SIMD_AVX2:
        return __builtin_cpu_supports("avx2") != 0;
    case PD_SIMD_AVX512:
        return __builtin_cpu_supports("avx512f") != 0;
#endif
    default:
        return 0;
    }
}

pd_simd pd_simd_best(void) {
    if (pd_simd_supported(PD_SIMD_AVX512))
        return PD_SIMD_AVX512;
    if (pd_simd_supported(PD_SIMD_AVX2))
        return PD_SIMD_AVX2;
    return pd_simd_supported(PD_SIMD_NEON) ? PD_SIMD_NEON : PD_SIMD_NONE;
}

const char *pd_simd_name(pd_simd backend) {
    switch (backend) {
    case PD_SIMD_NONE: return "portable";
    case PD_SIMD_NEON: return "neon";
    case PD_SIMD_AVX2: return "avx2";
    case PD_SIMD_AVX512: return "avx512";
    default: return "unknown";
    }
}

static void advance(pd_simd backend, const perdif_model *m, const double *x, double *y, int pull) {
    assert(pd_simd_supported(backend) && backend != PD_SIMD_NONE);
#ifdef PD_HAS_NEON
    (void)backend;
    neon_step(m, x, y, pull);
#elif defined(PD_HAS_X86)
    if (backend == PD_SIMD_AVX512)
        avx512_step(m, x, y, pull);
    else
        avx2_step(m, x, y, pull);
#else
    (void)backend;
    (void)m;
    (void)x;
    (void)y;
    (void)pull;
#endif
}

void pd_simd_push(pd_simd backend, const perdif_model *m, const double *x, double *y) {
    advance(backend, m, x, y, 0);
}

void pd_simd_pull(pd_simd backend, const perdif_model *m, const double *x, double *y) {
    advance(backend, m, x, y, 1);
}
