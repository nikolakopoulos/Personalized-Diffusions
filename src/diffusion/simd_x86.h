// The native dispatcher supplies ISA target attributes and <immintrin.h>.
// A separate test translation unit supplies portable SIMDe intrinsics.
#ifndef PD_X86
#error "Define PD_X86 before including the x86 kernels"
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
