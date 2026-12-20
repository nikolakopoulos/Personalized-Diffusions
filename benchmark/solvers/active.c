/* Fully corrective active-set experiment for min x'Qx + c'x on the simplex. */
#include "solvers.h"

#include <float.h>
#include <math.h>

enum { MAX_PROFILES = 30 };

// Minimize on the affine hull of the current face. Eliminate the first
// weight using 1' x = 1, so column i of D is e_{set[i]} - e_{set[0]}.
// Solve (D'QD) z = -D'(Q e_{set[0]} + c/2) by Cholesky. Q itself can be
// singular even when the profiles on this face are affinely independent.
static bool face_minimum(const double *Q, const double *c, int n, const int *set,
                         int count, double *z) {
    double L[MAX_PROFILES][MAX_PROFILES];
    const int a = set[0];
    const double *base = Q + a * n;
    double scale = base[a];
    for (int i = 1; i < count; ++i)
        scale = fmax(scale, Q[set[i] * n + set[i]]);
    // Subtracting similar profiles loses precision on the scale of the
    // original Gram. Decline unresolved pivots without adding a ridge.
    const double cutoff = 16 * count * DBL_EPSILON * scale;
    for (int i = 1; i < count; ++i) {
        const double *row = Q + set[i] * n;
        double rhs = (base[a] - row[a]) + 0.5 * (c[a] - c[set[i]]);
        for (int j = 1; j <= i; ++j) {
            double d = (row[set[j]] - row[a]) - (base[set[j]] - base[a]);
            for (int k = 1; k < j; ++k)
                d -= L[i][k] * L[j][k];
            if (j == i) {
                if (!isfinite(d) || d <= cutoff)
                    return false;
                L[i][i] = sqrt(d);
            } else {
                L[i][j] = d / L[j][j];
                rhs -= L[i][j] * z[j];
            }
        }
        z[i] = rhs / L[i][i];
    }
    z[0] = 1.0;
    for (int i = count - 1; i > 0; --i) {
        for (int j = i + 1; j < count; ++j)
            z[i] -= L[j][i] * z[j];
        z[i] /= L[i][i];
        if (!isfinite(z[i]))
            return false;
        z[0] -= z[i];
    }
    return isfinite(z[0]);
}

// If the affine minimizer leaves the simplex, advance to the first
// boundary, discard the blocking coordinate and solve on the smaller face.
static bool correct(const double *Q, const double *c, int n, int *set, int *count,
                    double *x, size_t *iterations) {
    double z[MAX_PROFILES];
    while (*count > 1) {
        if (*iterations >= (size_t)(4 * n))
            return false;
        ++*iterations;
        if (!face_minimum(Q, c, n, set, *count, z))
            return false;
        int blocker = -1;
        double step = 1.0;
        for (int k = 0; k < *count; ++k) {
            if (z[k] < 0.0) {
                const double w = x[set[k]];
                const double limit = w / (w - z[k]);
                if (limit <= step) {
                    step = limit;
                    blocker = k;
                }
            }
        }
        if (step <= 0.0)
            return false;
        int kept = 0;
        for (int k = 0; k < *count; ++k) {
            const int i = set[k];
            double w = blocker < 0 ? z[k] : x[i] + step * (z[k] - x[i]);
            if (!isfinite(w))
                return false;
            x[i] = k == blocker || w <= 0.0 ? 0.0 : w;
            if (x[i] > 0.0)
                set[kept++] = i;
        }
        *count = kept;
        if (blocker < 0)
            break;
    }
    return *count > 0;
}

bool pd_active(const double *Q, const double *c, int n, double tol, double *x,
               size_t *iterations) {
    if (!iterations)
        return false;
    *iterations = 0;
    if (!Q || !c || !x || n < 1 || n > MAX_PROFILES || !isfinite(tol) || tol < 0)
        return false;
    for (int i = 0; i < n * n; ++i)
        if (!isfinite(Q[i]))
            return false;

    int set[MAX_PROFILES], count = 1;
    double best = INFINITY;
    for (int i = 0; i < n; ++i) {
        const double value = Q[i * n + i] + c[i];
        if (!isfinite(value))
            return false;
        if (value < best) {
            best = value;
            set[0] = i;
        }
        x[i] = 0.0;
    }
    x[set[0]] = 1.0;

    for (;;) {
        // The minimum gradient gives the most violating vertex. Compute
        // the gap as a sum of nonnegative terms to avoid cancellation.
        double g[MAX_PROFILES];
        int enter = 0;
        for (int i = 0; i < n; ++i) {
            g[i] = c[i];
            for (int k = 0; k < count; ++k) {
                const int j = set[k];
                g[i] += 2.0 * Q[i * n + j] * x[j];
            }
            if (!isfinite(g[i]))
                return false;
            if (g[i] < g[enter])
                enter = i;
        }
        double mass = 0.0, gap = 0.0;
        for (int k = 0; k < count; ++k) {
            const int i = set[k];
            mass += x[i];
            gap += x[i] * (g[i] - g[enter]);
        }
        if (fabs(mass - 1.0) > 8 * n * DBL_EPSILON || !isfinite(gap))
            return false;
        if (gap <= tol)
            return true;
        if (count == n || x[enter] > 0.0)
            return false; // The last face solve could not resolve this gap.
        set[count++] = enter;
        if (!correct(Q, c, n, set, &count, x, iterations))
            return false;
    }
}
