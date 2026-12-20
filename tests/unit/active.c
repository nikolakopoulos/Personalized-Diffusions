/* Standalone tests for the experimental active-set solver. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "solvers.h"

// Verify against a dense gradient, independent of the working set.
static size_t solve(const double *Q, const double *c, int n, double tol, double *x) {
    size_t iterations;
    assert(pd_active(Q, c, n, tol, x, &iterations));
    assert(iterations <= (size_t)(4 * n));
    double mass = 0.0, average = 0.0, minimum = INFINITY;
    for (int i = 0; i < n; ++i) {
        assert(isfinite(x[i]) && x[i] >= 0.0);
        mass += x[i];
        double g = c[i];
        for (int j = 0; j < n; ++j)
            g += 2 * Q[i * n + j] * x[j];
        minimum = fmin(minimum, g);
        average += x[i] * g;
    }
    assert(fabs(mass - 1.0) < 1e-13 && fabs(average - minimum) <= tol);
    return iterations;
}

static void check_interior(void) {
    // Same target and two negatives as the closed-form fitting tests.
    const double rmse[] = {0.52, 0.08, 0.08, 0.08}, cr[] = {-0.8, -0.4};
    const double pair[] = {0.36, 0.04, 0.04, 0.08}, cp[] = {-1.2, -0.8};
    double x[30];
    assert(solve(rmse, cr, 2, 1e-12, x) == 1);
    assert(fabs(x[0] - 5.0 / 11) < 1e-14);
    assert(solve(pair, cp, 2, 1e-12, x) == 1);
    assert(fabs(x[0] - 2.0 / 3) < 1e-14);

    // Full dimension, then rescale to check the relative pivot test.
    double Q[30 * 30] = {0}, c[30] = {0};
    for (int j = 0; j < 30; ++j)
        Q[j * 30 + j] = 1;
    for (int trial = 0; trial < 2; ++trial) {
        assert(solve(Q, c, 30, trial ? 1e-32 : 1e-12, x) == 29);
        for (int j = 0; j < 30; ++j) {
            assert(fabs(x[j] - 1.0 / 30) < 1e-14);
            Q[j * 30 + j] *= 1e-20;
        }
    }
}

static void check_boundary(void) {
    // Closest point to (0,-1) in the triangle (0,1), (-2,0), (2,0).
    // Start at (0,1), then drop it and solve again on the opposite edge.
    const double Q[] = {1, 0, 0, 0, 4, -4, 0, -4, 4}, c[] = {2, 0, 0};
    double x[3];
    assert(solve(Q, c, 3, 1e-12, x) == 3);
    assert(x[0] == 0.0 && fabs(x[1] - 0.5) < 1e-14);

    // Positive weights below the production floor must remain distinct
    // from inactive zeros. A loose gap tolerance accepts the first vertex.
    const double identity[] = {1, 0, 0, 1}, tiny = 0x1p-36;
    const double linear[] = {-2 * (1 - tiny), -2 * tiny};
    assert(solve(identity, linear, 2, 1e-9, x) == 0 && x[1] == 0.0);
    assert(solve(identity, linear, 2, 1e-12, x) == 1);
    assert(fabs(x[1] - tiny) < 1e-20);
}

static void check_singular(void) {
    double x[4];
    const double zero[16] = {0}, c[4] = {0};
    assert(solve(zero, c, 1, 0, x) == 0 && x[0] == 1.0);
    assert(solve(zero, c, 4, 0, x) == 0 && x[0] == 1.0);

    // Two copies each of e_0 and e_1 admit a nonsingular edge.
    const double duplicate[] = {1, 1, 0, 0, 1, 1, 0, 0,
                                0, 0, 1, 1, 0, 0, 1, 1};
    assert(solve(duplicate, c, 4, 1e-12, x) == 1);
    assert(x[1] == 0.0 && x[3] == 0.0 && fabs(x[0] - 0.5) < 1e-14);

    // The linear term forces a third, dependent profile onto the face.
    // Decline the singular solve so the caller can restart safely.
    const double dependent[] = {0, 0, 0, 0, 1, -1, 0, -1, 1};
    const double linear[] = {0, -0.5, -0.5};
    size_t iterations;
    assert(!pd_active(dependent, linear, 3, 1e-12, x, &iterations));
    assert(iterations == 2);
}

static void check_invalid(void) {
    const double Q[] = {1, 0, 0, 1}, c[] = {0, 0};
    const double invalid[] = {1, NAN, NAN, 1};
    double x[2];
    size_t iterations = 10;
    assert(!pd_active(Q, c, 31, 1e-12, x, &iterations) && iterations == 0);
    assert(!pd_active(Q, c, 0, 1e-12, x, &iterations));
    assert(!pd_active(Q, c, 2, -1.0, x, &iterations));
    assert(!pd_active(Q, c, 2, INFINITY, x, &iterations));
    assert(!pd_active(invalid, c, 2, 1e-12, x, &iterations));
    assert(!pd_active(NULL, c, 2, 1e-12, x, &iterations));
    assert(!pd_active(Q, c, 2, 1e-12, x, NULL));
}

int main(void) {
    check_interior();
    check_boundary();
    check_singular();
    check_invalid();
    puts("PerDif active-set tests passed.");
    return 0;
}
