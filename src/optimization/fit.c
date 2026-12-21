/*
 Personalized Diffusions for recommendations.

 Code by: Dimitris Berberidis and Athanasios N. Nikolakopoulos
 University of Minnesota 2018-2019
*/

#include "optimization/fit.h"
#include "optimization/hull.h"
#include "optimization/quadratic.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
            pd_profiles(w->basis, w->steps, n, false);
        if (strategy != PERDIF_PPR)
            pd_profiles(w->basis + (n - GRID_POINTS), w->steps, n, true);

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

static void expanded_system(pd_fit_workspace *w, const double *X) {
    const int rows = w->rows, steps = w->steps, n = w->n;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, steps, 1.0,
                X, steps, w->basis, n, 0.0, w->scores, n);
    pd_quadratic(w->scores, rows, n, false, w->loss, w->system);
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
        expanded_system(w, X);
    } else if (w->reduced) {
        pd_quadratic(X, rows, steps, true, w->loss, w->reduced);
        pd_transform(steps, n, w->basis, w->reduced, w->system);
    } else {
        pd_quadratic(X, rows, steps, w->step_major, w->loss, w->system);
    }

    double weights[2 * GRID_POINTS];
    perdif_status status = pd_fit_simplex(w->system, n, w->basis ? weights : theta,
                                          mode, d, NULL);
    if (status != PERDIF_OK)
        return status;
    if (w->basis)
        cblas_dgemv(CblasRowMajor, CblasNoTrans, steps, n, 1.0, w->basis, n, weights, 1, 0.0,
                    theta, 1);
    if (d)
        d->objective = squared_error(w, walks, theta);
    return PERDIF_OK;
}

// Check the actual returned walk weights, even when diagnostics are disabled.
// The reduced path needs only G and b. On the explicit path take the gradient
// from residuals against the candidate design, independent of the profile Gram.
static bool verify_hull(const pd_fit_workspace *w, const double *x, const double *theta,
                        perdif_diagnostics *d) {
    const int s = w->steps, n = w->n;
    double g[2 * GRID_POINTS] = {0}, mass = 0, total = 0, minimum = INFINITY;
    for (int j = 0; j < n; ++j) {
        if (!isfinite(x[j]) || x[j] < 0)
            return false;
        mass += x[j];
    }
    for (int k = 0; k < s; ++k) {
        if (!isfinite(theta[k]) || theta[k] < 0)
            return false;
        total += theta[k];
    }
    d->feasibility = fabs(mass - 1.0);
    if (d->feasibility > 1e-12 || fabs(total - 1.0) > 1e-12)
        return false;

    if (w->reduced) {
        const double *G = w->reduced, *b = G + s * s;
        for (int k = 0; k < s; ++k) {
            double grad = b[k];
            for (int l = 0; l < s; ++l)
                grad += 2.0 * G[k * s + l] * theta[l];
            for (int j = 0; j < n; ++j)
                g[j] += w->basis[k * n + j] * grad;
        }
    } else {
        for (int i = 0; i < w->rows; ++i) {
            double residual = i == 0 || w->loss == PERDIF_PAIRWISE ? -1.0 : 0.0;
            for (int k = 0; k < s; ++k)
                residual += w->design[(size_t)i * s + k] * theta[k];
            for (int j = 0; j < n; ++j)
                g[j] += 2.0 * w->scores[(size_t)i * n + j] * residual;
        }
    }
    for (int j = 0; j < n; ++j)
        minimum = fmin(minimum, g[j]);
    d->dual_gap = 0;
    for (int j = 0; j < n; ++j)
        d->dual_gap += x[j] * (g[j] - minimum);
    return isfinite(d->dual_gap) && d->dual_gap <= 1e-12;
}

// Reuse the prepared layout. Short walks operate on the columns of B.
// Otherwise the columns of XB already represent those vertices, so the
// same pairwise line search can use the profile quadratic with B = I.
static bool try_hull(pd_fit_workspace *w, const double *walks, double *theta,
                     perdif_diagnostics *d) {
    const int s = w->steps, n = w->n;
    const double *X = design_matrix(w, walks);
    if (w->reduced)
        pd_quadratic(X, w->rows, s, true, w->loss, w->reduced);
    else
        expanded_system(w, X);
    const int dim = w->reduced ? s : n;
    const double *H = w->reduced ? w->reduced : w->system;
    const double *b = H + dim * dim;
    double x[2 * GRID_POINTS];
    bool flat = true;
    for (int i = 0; i < dim; ++i)
        flat = flat && H[i * dim + i] == 0 && b[i] == 0;
    if (flat) {
        d->reason = PERDIF_STOP_ZERO_CURVATURE;
        for (int j = 0; j < n; ++j)
            x[j] = 1.0 / n;
    } else {
        d->reason = PERDIF_STOP_GAP;
        if (!pd_hull(H, b, w->reduced ? w->basis : NULL, dim, n, 5e-13, x,
                     &d->iterations, &d->max_change))
            return false;
    }
    cblas_dgemv(CblasRowMajor, CblasNoTrans, s, n, 1.0, w->basis, n, x, 1, 0.0, theta, 1);
    return verify_hull(w, x, theta, d);
}

perdif_status pd_fit_run_hull(pd_fit_workspace *w, const double *walks, double *theta,
                               perdif_projection mode, perdif_diagnostics *d,
                               perdif_solver_info *info) {
    if (!w || !w->basis || !walks || !theta || (unsigned)mode > PERDIF_PROJECTION_REUSE)
        return PERDIF_INVALID_ARGUMENT;
    if (check_walks(walks, (size_t)w->rows * w->steps) != PERDIF_OK)
        return PERDIF_NUMERICAL_ERROR;
    perdif_diagnostics attempt = {0};
    bool accepted = try_hull(w, walks, theta, &attempt);
    if (info) {
        info->used = accepted ? PERDIF_SOLVER_HULL : PERDIF_SOLVER_PROJECTED;
        info->transfers = attempt.iterations;
    }
    if (!accepted)
        return run(w, walks, theta, mode, d); // Cold restart, including the requested projection.
    if (d) {
        *d = attempt;
        d->objective = squared_error(w, walks, theta);
    }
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
