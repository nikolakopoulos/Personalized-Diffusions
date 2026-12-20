/* Test the optimizer in isolation, including when CMake sets NDEBUG. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "optimization/fit.h"

static void check_distribution(const double *weights, size_t steps) {
    double sum = 0.0;
    for (size_t k = 0; k < steps; k++) {
        assert(isfinite(weights[k]) && weights[k] >= 0.0);
        sum += weights[k];
    }
    assert(fabs(sum - 1.0) < 1e-12);
}

static void check_losses(void) {
    // Each row is one step, with the target first and two negatives.
    const double walks[] = {0.4, 0.6, 0.0, 0.2, 0.0, 0.2};
    double theta[2];

    // For theta = (x, 1-x), the quadratic terms are .44 x² - .40 x
    // for RMSE and .36 x² - .48 x for the pairwise objective.
    assert(pd_optimize(3, 2, walks, PERDIF_FREE, PERDIF_RMSE, theta) == PERDIF_OK);
    check_distribution(theta, 2);
    assert(fabs(theta[0] - 5.0 / 11) < 1e-5);
    assert(pd_optimize(3, 2, walks, PERDIF_FREE, PERDIF_PAIRWISE, theta) == PERDIF_OK);
    check_distribution(theta, 2);
    assert(fabs(theta[0] - 2.0 / 3) < 1e-5);

    assert(pd_optimize(3, 2, walks, PERDIF_SINGLE_BEST, PERDIF_RMSE, theta) == PERDIF_OK);
    assert(theta[0] == 0.0 && theta[1] == 1.0);
    assert(pd_optimize(3, 2, walks, PERDIF_SINGLE_BEST, PERDIF_PAIRWISE, theta) == PERDIF_OK);
    assert(theta[0] == 1.0 && theta[1] == 0.0);
}

static void check_unreachable(void) {
    const double zeros[6] = {0};
    double theta[3];
    assert(pd_optimize(2, 3, zeros, PERDIF_FREE, PERDIF_RMSE, theta) == PERDIF_OK);
    for (size_t k = 0; k < 3; k++)
        assert(theta[k] == 1.0 / 3);
    assert(pd_optimize(2, 3, zeros, PERDIF_SINGLE_BEST, PERDIF_RMSE, theta) == PERDIF_OK);
    assert(theta[0] == 1.0 && theta[1] == 0.0 && theta[2] == 0.0);
}

static void check_dictionaries(void) {
    // With no reachable candidates, expect a uniform mixture of the profiles.
    // Check against closed forms beyond the 64-bit factorial range.
    enum { steps = 80 };
    double walks[2 * steps] = {0};
    double ppr[steps], hk[steps], both[steps];
    assert(pd_optimize(2, steps, walks, PERDIF_PPR, PERDIF_RMSE, ppr) == PERDIF_OK);
    assert(pd_optimize(2, steps, walks, PERDIF_HK, PERDIF_RMSE, hk) == PERDIF_OK);
    assert(pd_optimize(2, steps, walks, PERDIF_DICTIONARY, PERDIF_RMSE, both) == PERDIF_OK);
    for (int k = 0; k < steps; k++) {
        double expected_ppr = 0.0, expected_hk = 0.0;
        for (int j = 0; j < 15; j++) {
            const double a = 0.01 + j / 17.0;
            const double t = 1.0 + 10.0 * j / 17.0;
            expected_ppr += (1 - a) * pow(a, k) / (1 - pow(a, steps)) / 15;
            // At t <= 10, the tail above 79 is negligible at double precision.
            expected_hk += exp(-t) * pow(t, k) / tgamma(k + 1) / 15;
        }
        assert(fabs(ppr[k] / expected_ppr - 1.0) < 1e-12);
        assert(fabs(hk[k] / expected_hk - 1.0) < 1e-12);
        assert(fabs(both[k] / ((ppr[k] + hk[k]) / 2.0) - 1.0) < 1e-12);
    }

    // With a target reached immediately and a negative at the next step,
    // the combined dictionary should select its most concentrated PPR profile.
    walks[0] = 1.0;
    walks[3] = 1.0;
    const perdif_loss losses[] = {PERDIF_RMSE, PERDIF_PAIRWISE};
    for (size_t i = 0; i < 2; i++) {
        assert(pd_optimize(2, steps, walks, PERDIF_PPR, losses[i], ppr) == PERDIF_OK);
        assert(pd_optimize(2, steps, walks, PERDIF_HK, losses[i], hk) == PERDIF_OK);
        assert(pd_optimize(2, steps, walks, PERDIF_DICTIONARY, losses[i], both) == PERDIF_OK);
        check_distribution(ppr, steps);
        check_distribution(hk, steps);
        check_distribution(both, steps);
        assert(fabs(both[0] - 0.99) < 1e-6);
    }
}

// Compare the prepared path with the explicit candidate-by-profile design,
// reusing one workspace for different users, including failed and zero fits.
static void check_workspace(size_t rows, size_t steps) {
    enum { max_rows = 37, max_steps = 32 };
    assert(rows <= max_rows && steps <= max_steps);
    double walks[max_rows * max_steps] = {0}, actual[max_steps], reference[max_steps];
    const perdif_strategy strategies[] = {
        PERDIF_SINGLE_BEST, PERDIF_FREE, PERDIF_PPR, PERDIF_HK, PERDIF_DICTIONARY
    };
    const perdif_loss losses[] = {PERDIF_RMSE, PERDIF_PAIRWISE};
    for (size_t s = 0; s < sizeof(strategies) / sizeof(*strategies); ++s) {
        for (size_t l = 0; l < sizeof(losses) / sizeof(*losses); ++l) {
            pd_fit_workspace *w;
            assert(pd_fit_create(&w, rows, steps, strategies[s], losses[l]) == PERDIF_OK);
            assert(pd_fit_run(w, NULL, actual) == PERDIF_INVALID_ARGUMENT);
            assert(pd_fit_run(w, walks, NULL) == PERDIF_INVALID_ARGUMENT);
            // Include tiny probabilities where the squared Gram norm underflows,
            // zero curvature, and the initial data again after each edge case.
            for (int trial = 0; trial < 5; ++trial) {
                memset(walks, 0, rows * steps * sizeof(*walks));
                for (size_t k = 1; k < steps; ++k) {
                    double *p = walks + k * rows;
                    for (size_t i = 0; i < rows; ++i) {
                        if (trial == 0 || trial == 4)
                            p[i] = ((7 * k + 13 * i) % 17) / (17.0 * rows);
                        else if (trial == 1) // nearly cancelling pairwise differences
                            p[i] = (0.5 + (i % 2) * 1e-14) / rows;
                        else if (trial == 2)
                            p[i] = 1e-100 / (k + i);
                    }
                }
                assert(pd_optimize(rows, steps, walks, strategies[s], losses[l], reference) ==
                       PERDIF_OK);
                assert(pd_fit_run(w, walks, actual) == PERDIF_OK);
                check_distribution(actual, steps);
                for (size_t k = 0; k < steps; ++k)
                    assert(fabs(actual[k] - reference[k]) < 1e-10);
                walks[rows * steps - 1] = NAN;
                assert(pd_fit_run(w, walks, actual) == PERDIF_NUMERICAL_ERROR);
            }
            pd_fit_free(w);
        }
    }
}

// Independently compute the loss and gradient in step coordinates. In the
// dictionary case, x'B'g equals theta'g, so the profile coefficients are
// not needed to check the certificate returned in the public diagnostics.
static void check_certificates(void) {
    enum { rows = 5, steps = 4 };
    const double walks[steps * rows] = {
        0,    0,    0,    0,    0,
        0.31, 0.22, 0.12, 0.18, 0.13,
        0.23, 0.05, 0.06, 0.10, 0.08,
        0.33, 0.23, 0.19, 0.15, 0.01
    };
    for (int strategy = PERDIF_FREE; strategy <= PERDIF_DICTIONARY; ++strategy) {
        for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
            pd_fit_workspace *w;
            assert(pd_fit_create(&w, rows, steps, strategy, loss) == PERDIF_OK);
            double t[steps], grad[steps] = {0};
            perdif_diagnostics d;
            assert(pd_fit_run_ex(w, walks, t, PERDIF_PROJECTION_AUTO, &d) == PERDIF_OK);
            double objective = 0;
            for (int i = 0; i < rows; ++i) {
                double row[steps], residual = i == 0 || loss == PERDIF_PAIRWISE ? -1 : 0;
                for (int k = 0; k < steps; ++k) {
                    const double *p = walks + k * rows;
                    row[k] = i && loss == PERDIF_PAIRWISE ? p[0] - p[i] : p[i];
                    residual += t[k] * row[k];
                }
                for (int k = 0; k < steps; ++k)
                    grad[k] += 2 * row[k] * residual;
                objective += residual * residual;
            }
            assert(fabs(d.objective - objective) < 1e-12);
            assert(d.feasibility >= 0 && d.feasibility < 1e-12);
            assert(d.projections_reused <= d.iterations);
            if (strategy == PERDIF_SINGLE_BEST) {
                assert(d.reason == PERDIF_STOP_SINGLE_BEST && d.iterations == 0);
                assert(d.dual_gap == 0 && d.max_change == 0);
            } else {
                double dot = 0, low = INFINITY;
                for (int k = 0; k < steps; ++k) {
                    dot += t[k] * grad[k];
                    if (strategy == PERDIF_FREE)
                        low = fmin(low, grad[k]);
                }
                if (strategy != PERDIF_FREE) {
                    for (int j = 0; j < 30; ++j) {
                        if ((strategy == PERDIF_PPR && j >= 15) ||
                            (strategy == PERDIF_HK && j < 15))
                            continue;
                        double mass = 0, product = 0;
                        for (int k = 0; k < steps; ++k) {
                            double a = j < 15 ? pow(0.01 + j / 17.0, k)
                                             : pow(1 + 10 * (j - 15) / 17.0, k) / tgamma(k + 1);
                            product += a * grad[k];
                            mass += a;
                        }
                        low = fmin(low, product / mass);
                    }
                }
                assert(d.dual_gap >= 0 && fabs(d.dual_gap - (dot - low)) < 1e-12);
            }
            pd_fit_free(w);
        }
    }
}

static void check_stopping(void) {
    double t[2];
    pd_fit_workspace *w;
    perdif_diagnostics d;
    assert(pd_fit_create(&w, 2, 2, PERDIF_FREE, PERDIF_RMSE) == PERDIF_OK);
    const double slow[] = {0.5, 0.25, 0.50001, 0.25};
    assert(pd_fit_run_ex(w, slow, t, PERDIF_PROJECTION_AUTO, &d) == PERDIF_OK);
    assert(d.reason == PERDIF_STOP_LIMIT && d.iterations == 10000 && d.max_change > 1e-6);
    // The second column is the optimum for this nearly flat segment.
    double best = (1 - 0.50001) * (1 - 0.50001) + 0.25 * 0.25;
    assert(d.objective > best && d.objective - best <= d.dual_gap + 1e-14);

    const double zeros[4] = {0};
    assert(pd_fit_run_ex(w, zeros, t, PERDIF_PROJECTION_AUTO, &d) == PERDIF_OK);
    assert(d.reason == PERDIF_STOP_ZERO_CURVATURE && d.iterations == 0);
    assert(d.objective == 1 && d.dual_gap == 0 && d.max_change == 0);
    const double exact[] = {0, 0, 1, 0};
    assert(pd_fit_run_ex(w, exact, t, PERDIF_PROJECTION_AUTO, &d) == PERDIF_OK);
    assert(d.reason == PERDIF_STOP_TOLERANCE && d.max_change <= 1e-6);
    assert(d.iterations && !d.projections_reused && d.objective <= d.dual_gap + 1e-14);
    pd_fit_free(w);
}

static void check_errors(void) {
    double walks[] = {0.1, 0.2, 0.3, 0.4};
    double theta[2];
    assert(pd_optimize(1, 2, walks, PERDIF_FREE, PERDIF_RMSE, theta) ==
           PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(2, 2, NULL, PERDIF_FREE, PERDIF_RMSE, theta) == PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(2, 2, walks, PERDIF_FREE, PERDIF_RMSE, NULL) == PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(2, 2, walks, (perdif_strategy)99, PERDIF_RMSE, theta) ==
           PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(2, 2, walks, PERDIF_FREE, (perdif_loss)99, theta) ==
           PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(INT_MAX, INT_MAX, walks, PERDIF_FREE, PERDIF_RMSE, theta) ==
           PERDIF_INVALID_ARGUMENT);
    assert(pd_optimize(2, INT_MAX, walks, PERDIF_FREE, PERDIF_RMSE, theta) ==
           PERDIF_INVALID_ARGUMENT);
    walks[3] = NAN;
    assert(pd_optimize(2, 2, walks, PERDIF_SINGLE_BEST, PERDIF_RMSE, theta) ==
           PERDIF_NUMERICAL_ERROR);

    pd_fit_workspace *w;
    assert(pd_fit_create(NULL, 2, 2, PERDIF_FREE, PERDIF_RMSE) == PERDIF_INVALID_ARGUMENT);
    assert(pd_fit_create(&w, 2, INT_MAX, PERDIF_FREE, PERDIF_RMSE) == PERDIF_INVALID_ARGUMENT);
    assert(w == NULL);
    assert(pd_fit_run(NULL, walks, theta) == PERDIF_INVALID_ARGUMENT);
    pd_fit_free(NULL);
}

int main(void) {
    check_losses();
    check_certificates();
    check_stopping();
    check_unreachable();
    check_dictionaries();
    check_workspace(37, 4);  // reduced for all three dictionaries
    check_workspace(37, 16); // reduced only for the combined dictionary
    check_workspace(37, 32); // many walk lengths
    check_workspace(2, 4);   // few candidates
    check_errors();
    puts("PerDif fitting tests passed.");
    return 0;
}
