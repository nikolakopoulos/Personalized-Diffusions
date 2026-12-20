/* Test the optimizer in isolation, including when CMake sets NDEBUG. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>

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
}

int main(void) {
    check_losses();
    check_unreachable();
    check_dictionaries();
    check_errors();
    puts("PerDif fitting tests passed.");
    return 0;
}
