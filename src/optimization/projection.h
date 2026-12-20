#ifndef PD_OPTIMIZATION_PROJECTION_H
#define PD_OPTIMIZATION_PROJECTION_H

#include <stdint.h>
#include <perdif/perdif.h>

// Project x in place and return its maximum coordinate change from prev.
// Initialize *mask to zero for each fit. AUTO and REUSE record the strictly
// active coordinates before flooring for n = 15 or 30. Otherwise *mask is
// reset to zero. *reused reports acceptance of that mask in this projection.
// All pointers are required. n is positive.
double pd_project(double *restrict x, const double *restrict prev, int n,
                  perdif_projection mode, int *reused, uint32_t *mask);

// Compiled implementation of AUTO for the two profile dimensions.
const char *pd_projection_backend(void);

#endif
