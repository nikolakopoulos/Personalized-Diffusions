/*
 Personalized Diffusions for recommendations.

 Code by: Dimitris Berberidis and Athanasios N. Nikolakopoulos
 University of Minnesota 2018-2019
*/

#include "optimization/fit.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

enum { GRID_POINTS = 15, MAX_ITERATIONS = 10000 };

static double *matrix(size_t rows, size_t cols) {
    if (rows > SIZE_MAX / sizeof(double) / cols)
        return NULL;
    return calloc(rows * cols, sizeof(double));
}

// Euclidean projection onto the probability simplex. Remove coordinates
// below the threshold and recompute on the remaining set. The threshold
// can only increase. Translating by the maximum avoids precision loss when
// the gradient step is large.
static void project_simplex(double *x, int n) {
    double maximum = x[0];
    for (int j = 1; j < n; j++)
        if (x[j] > maximum)
            maximum = x[j];
    for (int j = 0; j < n; j++)
        x[j] -= maximum;

    double threshold = -1.0;
    int previous = 0;
    for (;;) {
        double sum = 0.0;
        int active = 0;
        for (int j = 0; j < n; j++) {
            if (x[j] > threshold) {
                sum += x[j];
                active++;
            }
        }
        if (!active || (previous && active >= previous))
            break;
        threshold = (sum - 1.0) / active;
        previous = active;
    }

    // Retain the reference implementation's floor for inactive coefficients.
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
        x[j] = x[j] > threshold ? x[j] - threshold : 1e-10;
        sum += x[j];
    }
    for (int j = 0; j < n; j++)
        x[j] /= sum;
}

// Minimize ||X x - y||² on the simplex. X is row-major by candidate.
// For RMSE, y = [1, 0, ...]. Pairwise fitting uses y = [1, 1, ...].
static perdif_status fit_simplex(const double *X, int rows, int n, perdif_loss loss,
                                 double *weights) {
    double *gram = matrix(n, (size_t)n + 3);
    if (!gram)
        return PERDIF_OUT_OF_MEMORY;
    double *b = gram + (size_t)n * n;
    double *x = b + n;
    double *next = x + n;

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, rows, 1.0, X, n, X, n, 0.0, gram,
                n);
    double norm_sq = 0.0;
    for (size_t i = 0; i < (size_t)n * n; i++)
        norm_sq += gram[i] * gram[i];
    if (!isfinite(norm_sq)) {
        free(gram);
        return PERDIF_NUMERICAL_ERROR;
    }

    for (int j = 0; j < n; j++)
        x[j] = 1.0 / n;
    for (int i = 0; i < (loss == PERDIF_RMSE ? 1 : rows); i++)
        for (int j = 0; j < n; j++)
            b[j] -= 2.0 * X[(size_t)i * n + j];

    // Unreachable candidates yield zero curvature. All mixtures then have
    // the same loss, so keep the uniform starting point.
    const double step = norm_sq > 0 ? 0.95 / sqrt(norm_sq) : 0;
    for (int iter = 0; step > 0 && iter < MAX_ITERATIONS; iter++) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, gram, n, x, 1, 0.0, next, 1);
        for (int j = 0; j < n; j++)
            next[j] = x[j] - step * (2.0 * next[j] + b[j]);

        project_simplex(next, n);
        double change = 0.0;
        for (int j = 0; j < n; j++) {
            double diff = fabs(next[j] - x[j]);
            if (diff > change)
                change = diff;
            x[j] = next[j];
        }
        if (change <= 1e-6)
            break;
    }
    memcpy(weights, x, (size_t)n * sizeof(*weights));
    free(gram);
    return PERDIF_OK;
}

// Truncate the reference PageRank and heat-kernel grids, normalizing each
// profile over steps 0..K. The recurrence for t^k/k! avoids factorial overflow.
static void profiles(double *basis, int steps, int stride, bool heat) {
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

// Learn a convex combination of the columns of D and set theta = D x.
static perdif_status fit_dictionary(const double *X, int rows, int steps,
                                    perdif_strategy strategy, perdif_loss loss, double *theta) {
    const int n = strategy == PERDIF_DICTIONARY ? 2 * GRID_POINTS : GRID_POINTS;
    double *basis = matrix(steps, n);
    double *scores = matrix(rows, n);
    perdif_status status = PERDIF_OUT_OF_MEMORY;
    if (basis && scores) {
        if (strategy != PERDIF_HK)
            profiles(basis, steps, n, false);
        if (strategy != PERDIF_PPR)
            profiles(basis + (n - GRID_POINTS), steps, n, true);

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, steps, 1.0, X, steps,
                    basis, n, 0.0, scores, n);
        double weights[2 * GRID_POINTS];
        status = fit_simplex(scores, rows, n, loss, weights);
        if (status == PERDIF_OK)
            cblas_dgemv(CblasRowMajor, CblasNoTrans, steps, n, 1.0, basis, n, weights, 1, 0.0,
                        theta, 1);
    }
    free(scores);
    free(basis);
    return status;
}

// Restrict theta to a single step. Strict comparison breaks ties in favor
// of the earliest step, including step zero when no candidate is reachable.
static void single_best(const double *walks, size_t rows, size_t steps, perdif_loss loss,
                        double *theta) {
    size_t best = 0;
    double minimum = INFINITY;
    for (size_t k = 0; k < steps; k++) {
        const double *p = walks + k * rows;
        double error = (1.0 - p[0]) * (1.0 - p[0]);
        for (size_t i = 1; i < rows; i++) {
            double residual = loss == PERDIF_RMSE ? p[i] : 1.0 - (p[0] - p[i]);
            error += residual * residual;
        }
        if (error < minimum) {
            minimum = error;
            best = k;
        }
    }
    memset(theta, 0, steps * sizeof(*theta));
    theta[best] = 1.0;
}

perdif_status pd_validate_fit(size_t n_candidates, size_t steps,
                              perdif_strategy strategy, perdif_loss loss) {
    if (steps < 2 || n_candidates < 2 || steps > INT_MAX ||
        n_candidates > INT_MAX || n_candidates > SIZE_MAX / sizeof(double) / steps ||
        (strategy == PERDIF_FREE && steps > SIZE_MAX / sizeof(double) / (steps + 3)) ||
        (unsigned)strategy > PERDIF_DICTIONARY ||
        (loss != PERDIF_RMSE && loss != PERDIF_PAIRWISE))
        return PERDIF_INVALID_ARGUMENT;
    return PERDIF_OK;
}

perdif_status pd_optimize(size_t n_candidates, size_t steps, const double *walks,
                          perdif_strategy strategy, perdif_loss loss, double *theta) {
    if (!walks || !theta || pd_validate_fit(n_candidates, steps, strategy, loss) != PERDIF_OK)
        return PERDIF_INVALID_ARGUMENT;

    for (size_t i = 0; i < n_candidates * steps; i++)
        if (!isfinite(walks[i]) || walks[i] < 0.0 || walks[i] > 1.0 + 1e-9)
            return PERDIF_NUMERICAL_ERROR;

    if (strategy == PERDIF_SINGLE_BEST) {
        single_best(walks, n_candidates, steps, loss, theta);
        return PERDIF_OK;
    }

    // Transpose the step-major probabilities into the candidate-by-step
    // design matrix. The reference pairwise objective retains the positive
    // row and replaces each negative row by positive minus negative.
    double *X = matrix(n_candidates, steps);
    if (!X)
        return PERDIF_OUT_OF_MEMORY;
    for (size_t k = 0; k < steps; k++) {
        const double *p = walks + k * n_candidates;
        X[k] = p[0];
        for (size_t i = 1; i < n_candidates; i++)
            X[i * steps + k] = loss == PERDIF_RMSE ? p[i] : p[0] - p[i];
    }
    perdif_status status =
        strategy == PERDIF_FREE
            ? fit_simplex(X, (int)n_candidates, (int)steps, loss, theta)
            : fit_dictionary(X, (int)n_candidates, (int)steps, strategy, loss, theta);
    free(X);
    return status;
}
