#ifndef PD_DIFFUSION_SIMD_H
#define PD_DIFFUSION_SIMD_H

#include "internal/model.h"

typedef enum pd_simd {
    PD_SIMD_NONE,
    PD_SIMD_NEON,
    PD_SIMD_AVX2,
    PD_SIMD_AVX512
} pd_simd;

int pd_simd_supported(pd_simd backend);
pd_simd pd_simd_best(void);
const char *pd_simd_name(pd_simd backend);

// Private entry points for eight active or zero-padded lanes per node.
// The caller selects a supported nonportable backend before entering.
void pd_simd_push(pd_simd backend, const perdif_model *m, const double *x, double *y);
void pd_simd_pull(pd_simd backend, const perdif_model *m, const double *x, double *y);

#endif
