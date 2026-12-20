// Analytic checks for the production convex-hull solver.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "optimization/hull.h"

// Independently check all feasible directions from theta to a vertex.
static size_t solve(const double *H, const double *b, const double *B, int s, int n, double *x) {
    size_t iterations;
    assert(pd_hull(H, b, B, s, n, 1e-12, x, &iterations, NULL));
    double mass = 0, theta[30] = {0};
    for (int j = 0; j < n; ++j) {
        assert(x[j] >= 0);
        mass += x[j];
        for (int i = 0; i < s; ++i)
            theta[i] += B[i * n + j] * x[j];
    }
    assert(fabs(mass - 1) < 1e-12);
    for (int j = 0; j < n; ++j) {
        double slope = 0;
        for (int i = 0; i < s; ++i) {
            double grad = b[i];
            for (int k = 0; k < s; ++k)
                grad += 2 * H[i * s + k] * theta[k];
            slope += grad * (B[i * n + j] - theta[i]);
        }
        assert(slope >= -1.01e-12);
    }
    return iterations;
}

static void test_duplicate_vertices(void) {
    // The rank-one quadratic is (theta[0] - theta[1] - 1/4)^2 up to a constant.
    // Duplicated endpoints exercise deterministic ties and exact zeros.
    const double H[] = {1, -1, -1, 1}, b[] = {-0.5, 0.5};
    const double B[] = {0.75, 0.75, 0.25, 0.25, 0.25, 0.25, 0.75, 0.75};
    double x[4];
    assert(solve(H, b, B, 2, 4, x) == 1);
    assert(x[0] == 0.75 && x[1] == 0 && x[2] == 0.25 && x[3] == 0);

    const double flat[4] = {0};
    assert(solve(flat, (double[]){1, 0}, B, 2, 4, x) == 0);
    assert(x[2] == 1);
    assert(solve(flat, flat, B, 2, 4, x) == 0);
    assert(x[0] == 1);
}

static void test_dictionary(void) {
    // Four walk lengths, thirty profiles. The closest profile to the
    // target is initially a mixture of all four lengths. The optimum on
    // the opposite face drops it and blends three of the pure profiles.
    enum { s = 4, n = 30 };
    double H[s * s] = {0}, B[s * n] = {0}, x[n];
    for (int i = 0; i < s; ++i) {
        H[i * s + i] = 1;
        B[i * n + i] = 1;
        for (int j = s; j < n; ++j)
            B[i * n + j] = 0.25;
    }
    const double b[] = {-1, -0.5, -0.5, 0.5};
    assert(solve(H, b, B, s, n, x) > 1);
    assert(fabs(x[0] - 0.5) < 1e-10);
    assert(fabs(x[1] - 0.25) < 1e-10 && fabs(x[2] - 0.25) < 1e-10);
    for (int j = 3; j < n; ++j)
        assert(x[j] == 0);
}

static void test_interior(void) {
    enum { n = 30 };
    double identity[n * n] = {0}, b[n] = {0}, x[n];
    for (int j = 0; j < n; ++j)
        identity[j * n + j] = 1;
    solve(identity, b, identity, n, n, x);
    for (int j = 0; j < n; ++j)
        assert(fabs(x[j] - 1.0 / n) < 1e-10);
}

static void test_errors(void) {
    size_t count;
    double one = 1, x;
    assert(solve(&one, &one, &one, 1, 1, &x) == 0 && x == 1);
    assert(!pd_hull(&one, &one, &one, 31, 1, 1e-12, &x, &count, NULL));
    assert(!pd_hull(&one, &one, &one, 1, 0, 1e-12, &x, &count, NULL));
    assert(!pd_hull(&one, &one, &one, 1, 1, NAN, &x, &count, NULL));
    assert(!pd_hull(&one, &one, (double[]){NAN}, 1, 1, 1e-12, &x, &count, NULL));

    // The narrow valley (x0-x1)^2 + 1e-6*x2^2 gives only tiny pairwise
    // transfers from the best vertex. Never certify an unfinished solve.
    const double H[] = {1, -1, 0, -1, 1, 0, 0, 0, 1e-6};
    const double B[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double weights[3];
    assert(!pd_hull(H, (double[3]){0}, B, 3, 3, 1e-12, weights, &count, NULL));
    assert(count == 4096);
}

int main(void) {
    test_duplicate_vertices();
    test_dictionary();
    test_interior();
    test_errors();
    puts("Walk-space hull solver tests passed.");
    return 0;
}
