#ifndef PD_OPTIMIZATION_QUADRATIC_H
#define PD_OPTIMIZATION_QUADRATIC_H

// Shared only by the prepared fitter and the solver study. Each translation
// unit can specialize these kernels for its own stopping and reporting rules.
#include "optimization/projection.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

enum { GRID_POINTS = 15, MAX_ITERATIONS = 10000 };

// All arrays are row-major.
// Store G = X'X followed by b = -2 X'y. The scalar reference uses a
// candidate-major design. Short batched fits already have X' in walk order.
static inline void pd_quadratic(const double *X, int rows, int n, bool step_major,
                                perdif_loss loss, double *gram) {
    const int ld = step_major ? rows : n;
    cblas_dgemm(CblasRowMajor, step_major ? CblasNoTrans : CblasTrans,
                step_major ? CblasTrans : CblasNoTrans, n, n, rows, 1.0, X, ld, X, ld,
                0.0, gram, n);

    // RMSE uses y = [1, 0, ...]. Pairwise fitting uses y = [1, 1, ...].
    double *b = gram + (size_t)n * n;
    for (int j = 0; j < n; ++j) {
        const double *column = X + (step_major ? (size_t)j * rows : (size_t)j);
        const int stride = step_major ? 1 : n;
        b[j] = -2.0 * column[0];
        if (loss == PERDIF_PAIRWISE)
            for (int i = 1; i < rows; ++i)
                b[j] -= 2.0 * column[(size_t)i * stride];
    }
}

// For a feasible mixture x and g = gradient f(x), convexity bounds the
// remaining improvement by x'g - min(g). Form differences before summing
// so a nearly constant gradient cannot produce a negative gap by cancellation.
static inline void pd_certificate(const double *gram, const double *b, const double *x,
                                  double *gradient, int n, perdif_diagnostics *d) {
    double minimum = INFINITY, mass = 0.0, violation = 0.0;
    for (int i = 0; i < n; ++i) {
        double g = b[i];
        for (int j = 0; j < n; ++j)
            g += 2.0 * gram[(size_t)i * n + j] * x[j];
        gradient[i] = g;
        minimum = fmin(minimum, g);
        mass += x[i];
        violation = fmax(violation, -x[i]);
    }
    d->feasibility = fmax(violation, fabs(mass - 1.0));
    d->dual_gap = 0.0;
    for (int j = 0; j < n; ++j)
        d->dual_gap += x[j] * (gradient[j] - minimum);
}

// Optional stopping criterion for the experimental driver. All public
// callers pass NULL. A driver uses this record instead of the public d.
typedef struct {
    double tolerance;
    size_t steps;
    bool accepted;
} pd_gap_stop;

// gram holds n*n matrix entries, the n-vector b and scratch for two n-vectors.
// Minimize x'Gx + b'x over the simplex. Both fitting paths use the same
// profile-space Gram for the step size, even when the walk space is smaller.
static inline perdif_status pd_fit_simplex(double *gram, int n, double *weights,
                                           perdif_projection mode, perdif_diagnostics *d,
                                           pd_gap_stop *stop) {
    double *b = gram + (size_t)n * n;
    double *x = b + n;
    double *next = x + n;
    double norm_sq = 0.0;
    for (size_t i = 0; i < (size_t)n * n; i++)
        norm_sq += gram[i] * gram[i];
    if (!isfinite(norm_sq))
        return PERDIF_NUMERICAL_ERROR;

    for (int j = 0; j < n; j++)
        x[j] = 1.0 / n;

    // Unreachable candidates yield zero curvature. All mixtures then have
    // the same loss, so keep the uniform starting point.
    const double step = norm_sq > 0 ? 0.95 / sqrt(norm_sq) : 0;
    // Only carry an active set between iterations of this fit.
    uint32_t mask = 0;
    size_t iterations = 0, hits = 0;
    if (stop) {
        stop->accepted = false;
        stop->steps = 0;
    }
    double change = 0.0;
    while (step > 0 && iterations < MAX_ITERATIONS) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, gram, n, x, 1, 0.0, next, 1);
        // The research driver can test the gap on the current iterate
        // using the product already available for the gradient step.
        if (stop && stop->tolerance > 0 && iterations && iterations % 16 == 0) {
            double minimum = INFINITY, gap = 0;
            for (int j = 0; j < n; ++j)
                minimum = fmin(minimum, 2.0 * next[j] + b[j]);
            for (int j = 0; j < n; ++j)
                gap += x[j] * (2.0 * next[j] + b[j] - minimum);
            if (gap <= stop->tolerance) {
                stop->accepted = true;
                break;
            }
        }
        for (int j = 0; j < n; j++)
            next[j] = x[j] - step * (2.0 * next[j] + b[j]);

        int reused;
        change = pd_project(next, x, n, mode, &reused, &mask);
        hits += reused;
        ++iterations;
        double *tmp = x;
        x = next;
        next = tmp;
        if (change <= 1e-6)
            break;
    }
    if (stop)
        stop->steps = iterations;
    if (d) {
        d->iterations = iterations;
        d->projections_reused = hits;
        d->max_change = change;
        d->reason = !iterations ? PERDIF_STOP_ZERO_CURVATURE
                                : (change <= 1e-6 ? PERDIF_STOP_TOLERANCE : PERDIF_STOP_LIMIT);
        pd_certificate(gram, b, x, next, n, d);
    }
    memcpy(weights, x, (size_t)n * sizeof(*weights));
    return PERDIF_OK;
}

// Truncate the reference PageRank and heat-kernel grids, normalizing each
// profile over steps 0..K. The recurrence for t^k/k! avoids factorial overflow.
static inline void pd_profiles(double *basis, int steps, int stride, bool heat) {
    const double width = (heat ? 10.0 : 1.0) / (GRID_POINTS + 2);
    for (int j = 0; j < GRID_POINTS; j++) {
        const double parameter = (heat ? 1.0 : 0.01) + width * j;
        double weight = heat ? 1.0 : 1.0 - parameter;
        double sum = 0.0;
        for (int k = 0; k < steps; k++) {
            if (k > 0)
                weight *= heat ? parameter / k : parameter;
            basis[(size_t)k * stride + j] = weight;
            sum += weight;
        }
        for (int k = 0; k < steps; k++)
            basis[(size_t)k * stride + j] /= sum;
    }
}

// reduced has s*s + s + s*n entries, including scratch. system receives n*n + n.
// Transform the small walk-space quadratic using the normalized profiles B.
// (XB)'(XB) = B'(X'X)B and -2(XB)'y = B'(-2X'y).
static inline void pd_transform(int s, int n, const double *basis, double *reduced,
                                double *system) {
    double *linear = reduced + (size_t)s * s;
    double *product = linear + s;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s, n, s, 1.0,
                reduced, s, basis, n, 0.0, product, n);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, s, 1.0,
                basis, n, product, n, 0.0, system, n);
    cblas_dgemv(CblasRowMajor, CblasTrans, s, n, 1.0, basis, n, linear, 1, 0.0,
                system + (size_t)n * n, 1);
}

#endif
