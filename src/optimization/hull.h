#ifndef PD_OPTIMIZATION_HULL_H
#define PD_OPTIMIZATION_HULL_H

#include <stdbool.h>
#include <stddef.h>

// Minimize theta'H theta + b'theta for theta = Bx, x in the n-simplex.
// B is s-by-n, row-major. NULL denotes the identity for an already expanded
// profile quadratic (s == n). False means the iterate must be discarded.
bool pd_hull(const double *H, const double *b, const double *B, int s, int n, double tol,
             double *x, size_t *transfers, double *last_change);

#endif
