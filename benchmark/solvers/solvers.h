#ifndef PERDIF_EXPERIMENTAL_SOLVERS_H
#define PERDIF_EXPERIMENTAL_SOLVERS_H

#include <stdbool.h>
#include <stddef.h>

// Both methods return a feasible mixture of at most 30 profiles. A false
// return requires a cold restart with the reference solver. All matrices
// are row-major. tol is an absolute bound on the simplex dual gap.
bool pd_active(const double *Q, const double *c, int n, double tol, double *x, size_t *iterations);
bool pd_hull(const double *H, const double *b, const double *B, int s, int n, double tol,
             double *x, size_t *iterations);

#endif
