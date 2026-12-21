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

#include "diffusion/simd_x86.h"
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
