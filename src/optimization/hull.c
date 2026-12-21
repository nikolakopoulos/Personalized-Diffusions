// Pairwise Frank-Wolfe on the convex hull of the columns of B.
// The walk-space Gram H is symmetric positive semidefinite.
#include "optimization/hull.h"

#include <math.h>
#include <string.h>

enum { MAX_DIM = 30, MAX_TRANSFERS = 4096 };

// Evaluate each vertex B_j' (H B_j + b) one walk row at a time. The
// innermost loops scan contiguous profiles, with no profile Gram matrix.
static int best_vertex(const double *H, const double *b, const double *B, int s, int n) {
    double cost[MAX_DIM] = {0}, row[MAX_DIM];
    if (!B) {
        for (int i = 0; i < n; ++i)
            cost[i] = H[i * n + i] + b[i];
    } else {
        for (int i = 0; i < s; ++i) {
            for (int j = 0; j < n; ++j)
                row[j] = b[i];
            for (int k = 0; k < s; ++k)
                for (int j = 0; j < n; ++j)
                    row[j] += H[i * s + k] * B[k * n + j];
            for (int j = 0; j < n; ++j)
                cost[j] += row[j] * B[i * n + j];
        }
    }
    int best = 0;
    for (int j = 0; j < n; ++j) {
        if (!isfinite(cost[j]))
            return -1;
        if (cost[j] < cost[best])
            best = j;
    }
    return best;
}

static double quadratic(const double *H, const double *d, int s) {
    double value = 0.0;
    for (int i = 0; i < s; ++i) {
        double row = 0.0;
        for (int k = 0; k < s; ++k)
            row += H[i * s + k] * d[k];
        value += d[i] * row;
    }
    return value;
}

bool pd_hull(const double *H, const double *b, const double *B, int s, int n, double tol,
             double *x, size_t *iterations, double *last_change) {
    if (!iterations)
        return false;
    *iterations = 0;
    if (last_change)
        *last_change = 0.0;
    if (!H || !b || (!B && s != n) || !x || s < 1 || s > MAX_DIM || n < 1 || n > MAX_DIM ||
        !isfinite(tol) || tol < 0)
        return false;

    int start = best_vertex(H, b, B, s, n);
    if (start < 0)
        return false;
    memset(x, 0, n * sizeof(*x));
    x[start] = 1.0;

    for (;;) {
        // Reconstruct theta from the current support so the final certificate
        // describes the returned mixture even after many transfers.
        double theta[MAX_DIM] = {0}, g[MAX_DIM] = {0};
        if (B) {
            for (int j = 0; j < n; ++j)
                if (x[j] > 0)
                    for (int i = 0; i < s; ++i)
                        theta[i] += x[j] * B[i * n + j];
        } else {
            memcpy(theta, x, (size_t)n * sizeof(*x));
        }
        for (int i = 0; i < s; ++i) {
            double grad = b[i];
            for (int k = 0; k < s; ++k)
                grad += 2.0 * H[i * s + k] * theta[k];
            if (B) {
                for (int j = 0; j < n; ++j)
                    g[j] += grad * B[i * n + j];
            } else {
                g[i] = grad;
            }
        }

        // Strict comparisons resolve ties by the first profile index.
        int to = 0, from = -1;
        for (int j = 0; j < n; ++j) {
            if (!isfinite(g[j]))
                return false;
            if (g[j] < g[to])
                to = j;
            if (x[j] > 0 && (from < 0 || g[j] > g[from]))
                from = j;
        }
        double gap = 0.0, mass = 0.0;
        for (int j = 0; j < n; ++j) {
            gap += x[j] * (g[j] - g[to]);
            mass += x[j];
        }
        if (!isfinite(gap) || fabs(mass - 1.0) > 1e-12)
            return false;
        if (gap <= tol)
            return true;
        if (*iterations == MAX_TRANSFERS)
            return false;

        // Along d the change is -alpha * descent + alpha^2 * d'Hd.
        // A flat direction with positive descent drops the entire donor.
        double d[MAX_DIM];
        for (int i = 0; i < s; ++i)
            d[i] = B ? B[i * n + to] - B[i * n + from] : (i == to) - (i == from);
        double descent = g[from] - g[to], curvature = quadratic(H, d, s);
        if (!isfinite(curvature) || !(descent > 0.0))
            return false;
        double alpha = curvature > 0 ? fmin(x[from], 0.5 * descent / curvature) : x[from];
        if (x[from] - alpha == x[from] || x[to] + alpha == x[to])
            return false;
        x[from] -= alpha;
        x[to] += alpha;
        if (last_change)
            *last_change = alpha;
        ++*iterations;
    }
}
