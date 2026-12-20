/*
 Personalized Diffusions for recommendations.

 Code by: Dimitris Berberidis and Athanasios N. Nikolakopoulos
 University of Minnesota 2018-2019
*/

#include "optimization/fit.h"
#include "optimization/projection.h"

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

struct pd_fit_workspace {
    int rows, steps, n; // candidates, walk lengths, simplex dimension
    perdif_strategy strategy;
    perdif_loss loss;
    bool step_major;   // design layout selected at preparation time
    double *basis;     // steps by n, fixed for the lifetime of the workspace
    double *system;    // n by n Gram, linear term and two solver vectors
    double *design;    // explicit candidate design or pairwise differences
    double *scores;    // explicit dictionary scores for the reference and long walks
    double *reduced;   // walk-space Gram, linear term and intermediate product
};

static double *matrix(size_t rows, size_t cols) {
    if (rows > SIZE_MAX / sizeof(double) / cols)
        return NULL;
    return calloc(rows * cols, sizeof(double));
}

const char *perdif_projection_backend(void) {
    return pd_projection_backend();
}

// Store G = X'X followed by b = -2 X'y. The scalar reference uses a
// candidate-major design. Short batched fits already have X' in walk order.
static void quadratic(const double *X, int rows, int n, bool step_major, perdif_loss loss,
                      double *gram) {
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
static void certificate(const double *gram, const double *b, const double *x,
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

// Evaluate residuals using the actual returned step weights. This includes
// the constant term and avoids subtracting nearly equal quadratic terms.
static double squared_error(const pd_fit_workspace *w, const double *walks,
                            const double *theta) {
    double error = 0.0;
    for (int i = 0; i < w->rows; ++i) {
        const bool difference = i && w->loss == PERDIF_PAIRWISE;
        double residual = (i == 0 || difference) ? -1.0 : 0.0;
        for (int k = 0; k < w->steps; ++k) {
            const double *p = walks + (size_t)k * w->rows;
            residual += theta[k] * (difference ? p[0] - p[i] : p[i]);
        }
        error += residual * residual;
    }
    return error;
}

// Minimize x'Gx + b'x over the simplex. Both fitting paths use the same
// profile-space Gram for the step size, even when the walk space is smaller.
static perdif_status fit_simplex(double *gram, int n, double *weights,
                                 perdif_projection mode, perdif_diagnostics *d) {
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
    double change = 0.0;
    while (step > 0 && iterations < MAX_ITERATIONS) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, gram, n, x, 1, 0.0, next, 1);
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
    if (d) {
        d->iterations = iterations;
        d->projections_reused = hits;
        d->max_change = change;
        d->reason = !iterations ? PERDIF_STOP_ZERO_CURVATURE
                                : (change <= 1e-6 ? PERDIF_STOP_TOLERANCE : PERDIF_STOP_LIMIT);
        certificate(gram, b, x, next, n, d);
    }
    memcpy(weights, x, (size_t)n * sizeof(*weights));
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

// Restrict theta to a single step. Strict comparison breaks ties in favor
// of the earliest step, including step zero when no candidate is reachable.
static double single_best(const double *walks, size_t rows, size_t steps, perdif_loss loss,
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
    return minimum;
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

static void release_buffers(pd_fit_workspace *w) {
    free(w->basis);
    free(w->system);
    free(w->design);
    free(w->scores);
    free(w->reduced);
}

// w is initially zeroed. For short walks avoid expanding the candidate
// matrix to 15 or 30 profiles. For long walks or few candidates the direct
// path avoids a potentially large steps-by-steps Gram.
static perdif_status prepare(pd_fit_workspace *w, size_t rows, size_t steps,
                             perdif_strategy strategy, perdif_loss loss, bool reference) {
    w->rows = (int)rows;
    w->steps = (int)steps;
    w->strategy = strategy;
    w->loss = loss;
    if (strategy == PERDIF_SINGLE_BEST)
        return PERDIF_OK;

    const bool dictionary = strategy != PERDIF_FREE;
    const int profiles_count = strategy == PERDIF_DICTIONARY ? 2 * GRID_POINTS : GRID_POINTS;
    const int n = dictionary ? profiles_count : w->steps;
    w->n = n;
    w->system = matrix(n, (size_t)n + 3);
    if (!w->system)
        return PERDIF_OUT_OF_MEMORY;

    if (dictionary) {
        w->basis = matrix(steps, n);
        if (!w->basis)
            return PERDIF_OUT_OF_MEMORY;
        if (strategy != PERDIF_HK)
            profiles(w->basis, w->steps, n, false);
        if (strategy != PERDIF_PPR)
            profiles(w->basis + (n - GRID_POINTS), w->steps, n, true);

        if (!reference && steps < (size_t)n && steps < rows) {
            w->reduced = matrix(steps, steps + 1 + n);
            if (!w->reduced)
                return PERDIF_OUT_OF_MEMORY;
        } else {
            w->scores = matrix(rows, n);
            if (!w->scores)
                return PERDIF_OUT_OF_MEMORY;
        }
    }
    w->step_major = !reference && !w->scores;
    if (!w->step_major || loss == PERDIF_PAIRWISE) {
        w->design = matrix(rows, steps);
        if (!w->design)
            return PERDIF_OUT_OF_MEMORY;
    }
    return PERDIF_OK;
}

perdif_status pd_fit_create(pd_fit_workspace **out, size_t n_candidates, size_t steps,
                            perdif_strategy strategy, perdif_loss loss) {
    if (!out)
        return PERDIF_INVALID_ARGUMENT;
    *out = NULL;
    if (pd_validate_fit(n_candidates, steps, strategy, loss) != PERDIF_OK)
        return PERDIF_INVALID_ARGUMENT;

    pd_fit_workspace *w = calloc(1, sizeof(*w));
    if (!w)
        return PERDIF_OUT_OF_MEMORY;
    perdif_status status = prepare(w, n_candidates, steps, strategy, loss, false);
    if (status != PERDIF_OK) {
        pd_fit_free(w);
        return status;
    }
    *out = w;
    return PERDIF_OK;
}

void pd_fit_free(pd_fit_workspace *w) {
    if (w) {
        release_buffers(w);
        free(w);
    }
}

// Transform the small walk-space quadratic using the normalized profiles B.
// (XB)'(XB) = B'(X'X)B and -2(XB)'y = B'(-2X'y).
static void transform(pd_fit_workspace *w) {
    const int s = w->steps, n = w->n;
    double *linear = w->reduced + (size_t)s * s;
    double *product = linear + s;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s, n, s, 1.0,
                w->reduced, s, w->basis, n, 0.0, product, n);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, s, 1.0,
                w->basis, n, product, n, 0.0, w->system, n);
    cblas_dgemv(CblasRowMajor, CblasTrans, s, n, 1.0, w->basis, n, linear, 1, 0.0,
                w->system + (size_t)n * n, 1);
}

static perdif_status check_walks(const double *walks, size_t count) {
    for (size_t i = 0; i < count; i++)
        if (!isfinite(walks[i]) || walks[i] < 0.0 || walks[i] > 1.0 + 1e-9)
            return PERDIF_NUMERICAL_ERROR;
    return PERDIF_OK;
}

// Keep the positive row intact in both losses. Subtract the negative
// probabilities before forming any products to avoid cancellation.
static const double *design_matrix(pd_fit_workspace *w, const double *walks) {
    if (!w->design)
        return walks; // step-major RMSE needs no conversion
    const int rows = w->rows, steps = w->steps;
    for (int k = 0; k < steps; ++k) {
        const double *p = walks + (size_t)k * rows;
        if (w->step_major) {
            double *column = w->design + (size_t)k * rows;
            column[0] = p[0];
            for (int i = 1; i < rows; ++i)
                column[i] = p[0] - p[i];
        } else {
            w->design[k] = p[0];
            for (int i = 1; i < rows; ++i)
                w->design[(size_t)i * steps + k] = w->loss == PERDIF_RMSE ? p[i] : p[0] - p[i];
        }
    }
    return w->design;
}

static perdif_status run(pd_fit_workspace *w, const double *walks, double *theta,
                         perdif_projection mode, perdif_diagnostics *d) {
    const int rows = w->rows, steps = w->steps, n = w->n;
    if (w->strategy == PERDIF_SINGLE_BEST) {
        double error = single_best(walks, rows, steps, w->loss, theta);
        if (d)
            *d = (perdif_diagnostics){.reason = PERDIF_STOP_SINGLE_BEST, .objective = error};
        return PERDIF_OK;
    }

    const double *X = design_matrix(w, walks);
    if (w->scores) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, steps, 1.0,
                    X, steps, w->basis, n, 0.0, w->scores, n);
        quadratic(w->scores, rows, n, false, w->loss, w->system);
    } else if (w->reduced) {
        quadratic(X, rows, steps, true, w->loss, w->reduced);
        transform(w);
    } else {
        quadratic(X, rows, steps, w->step_major, w->loss, w->system);
    }

    double weights[2 * GRID_POINTS];
    perdif_status status = fit_simplex(w->system, n, w->basis ? weights : theta, mode, d);
    if (status != PERDIF_OK)
        return status;
    if (w->basis)
        cblas_dgemv(CblasRowMajor, CblasNoTrans, steps, n, 1.0, w->basis, n, weights, 1, 0.0,
                    theta, 1);
    if (d)
        d->objective = squared_error(w, walks, theta);
    return PERDIF_OK;
}

perdif_status pd_fit_run(pd_fit_workspace *w, const double *walks, double *theta) {
    return pd_fit_run_ex(w, walks, theta, PERDIF_PROJECTION_AUTO, NULL);
}

perdif_status pd_fit_run_ex(pd_fit_workspace *w, const double *walks, double *theta,
                             perdif_projection mode, perdif_diagnostics *d) {
    if (!w || !walks || !theta || (unsigned)mode > PERDIF_PROJECTION_REUSE)
        return PERDIF_INVALID_ARGUMENT;
    if (check_walks(walks, (size_t)w->rows * w->steps) != PERDIF_OK)
        return PERDIF_NUMERICAL_ERROR;
    return run(w, walks, theta, mode, d);
}

perdif_status pd_optimize(size_t n_candidates, size_t steps, const double *walks,
                          perdif_strategy strategy, perdif_loss loss, double *theta) {
    if (!walks || !theta || pd_validate_fit(n_candidates, steps, strategy, loss) != PERDIF_OK)
        return PERDIF_INVALID_ARGUMENT;
    if (check_walks(walks, n_candidates * steps) != PERDIF_OK)
        return PERDIF_NUMERICAL_ERROR;

    // Keep a directly expanded design as a reference for the prepared path.
    pd_fit_workspace w = {0};
    perdif_status status = prepare(&w, n_candidates, steps, strategy, loss, true);
    if (status == PERDIF_OK)
        status = run(&w, walks, theta, PERDIF_PROJECTION_BASELINE, NULL);
    release_buffers(&w);
    return status;
}
