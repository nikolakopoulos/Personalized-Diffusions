// Compare solutions to the same per-user least-squares problem. Nothing in
// this program changes the optimizer selected by the installed library.
#include "cli.h"
#include "optimization/quadratic.h"
#include "optimization/hull.h"
#include "solvers.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCK = 8, DIM = 2 * GRID_POINTS };
enum method { BASELINE, GAP, ACTIVE, HULL, METHODS };
static const char *const names[] = {"baseline", "gap", "active", "hull"};

typedef struct {
    double theta[BLOCK * DIM], gaps[BLOCK], *scores;
    double fit_s, score_s;
    size_t users, steps, gap_stops, fallbacks, fallback_steps, support, flat, vertices;
    double max_gap, loss_delta, max_loss_increase, max_theta_delta, max_score_delta;
    size_t changed_ranks, changed_hits, max_rank_shift;
    perdif_metrics metrics;
} run_t;

static double timer(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        fail("Cannot read monotonic clock");
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void check(perdif_status status) {
    if (status != PERDIF_OK)
        fail("%s", perdif_strerror(status));
}

static perdif_query query(const split_t *split, size_t u) {
    size_t start = split->offsets[u];
    return (perdif_query){{split->items + start, split->offsets[u + 1] - start},
                          {split->candidates[u], split->count}};
}

// Recompute the gap at the *returned* walk weights, independent of the
// solver's stopping test and of the profile-space Gram matrix.
static double certificate(const double *H, const double *b, const double *B, int s, int n,
                          const double *x, double *theta) {
    double mass = 0, g[DIM] = {0}, minimum = INFINITY, gap = 0;
    for (int j = 0; j < n; ++j) {
        if (!isfinite(x[j]) || x[j] < 0)
            return INFINITY;
        mass += x[j];
    }
    if (fabs(mass - 1.0) > 1e-12)
        return INFINITY;
    cblas_dgemv(CblasRowMajor, CblasNoTrans, s, n, 1.0, B, n, x, 1, 0.0, theta, 1);
    for (int i = 0; i < s; ++i) {
        double grad = b[i];
        for (int k = 0; k < s; ++k)
            grad += 2.0 * H[i * s + k] * theta[k];
        for (int j = 0; j < n; ++j)
            g[j] += B[i * n + j] * grad;
    }
    for (int j = 0; j < n; ++j)
        minimum = fmin(minimum, g[j]);
    for (int j = 0; j < n; ++j)
        gap += x[j] * (g[j] - minimum);
    return gap;
}

static void fit(run_t *run, enum method method, size_t u, const double *walks, int rows,
                const double *B, int s, int n, perdif_loss loss, double tolerance) {
    double H[DIM * (2 * DIM + 1)], Q[DIM * (DIM + 3)], x[DIM];
    double *b = H + s * s, *theta = run->theta + u * s;
    pd_quadratic(walks, rows, s, true, loss, H);
    if (method != HULL)
        pd_transform(s, n, B, H, Q);

    bool flat = true;
    for (int i = 0; i < s; ++i)
        flat = flat && H[i * s + i] == 0 && b[i] == 0;
    run->flat += flat;
    size_t steps = 0;
    bool ok = true;
    // Leave room for reassociation when checking the final gap in walk space.
    const double target = 5e-13;
    double limit = INFINITY;
    if (method == BASELINE || method == GAP) {
        pd_gap_stop stop = {.tolerance = method == GAP ? tolerance : 0};
        check(pd_fit_simplex(Q, n, x, PERDIF_PROJECTION_AUTO, NULL, &stop));
        steps = stop.steps;
        if (stop.accepted)
            limit = tolerance;
    } else if (flat) {
        // Match the production tie policy when all candidates are unreachable.
        for (int j = 0; j < n; ++j)
            x[j] = 1.0 / n;
    } else {
        limit = 1e-12;
        ok = method == ACTIVE ? pd_active(Q, Q + n * n, n, target, x, &steps)
                              : pd_hull(H, b, B, s, n, target, x, &steps, NULL);
    }
    run->steps += steps;
    double gap = ok ? certificate(H, b, B, s, n, x, theta) : INFINITY;
    if (method != BASELINE && (!isfinite(gap) || gap > limit)) {
        // Charge the failed attempt and a fresh baseline solve to this method.
        if (method == HULL)
            pd_transform(s, n, B, H, Q);
        pd_gap_stop stop = {0};
        check(pd_fit_simplex(Q, n, x, PERDIF_PROJECTION_AUTO, NULL, &stop));
        ++run->fallbacks;
        run->fallback_steps += stop.steps;
        gap = certificate(H, b, B, s, n, x, theta);
    } else if (method == GAP && isfinite(limit)) {
        ++run->gap_stops;
    } else if ((method == ACTIVE || method == HULL) && !flat && steps == 0) {
        ++run->vertices;
    }
    if (!isfinite(gap))
        fail("Invalid mixture or gap for %s", names[method]);
    run->gaps[u] = gap;
    run->max_gap = fmax(gap, run->max_gap);
    for (int j = 0; j < n; ++j)
        run->support += x[j] > 0;
}

static size_t rank(const double *scores, size_t count) {
    size_t position = 1;
    for (size_t i = 1; i < count; ++i)
        position += scores[i] >= scores[0];
    return position;
}

// Untimed validation uses the candidate design, including the constant
// residual term. Evaluate *differences* per row before summing to retain
// small changes even when the pairwise objective is dominated by constants.
static void compare(run_t *run, const run_t *base, size_t u, const double *walks, int rows,
                    int s, perdif_loss loss, size_t count) {
    const double *theta = run->theta + u * s, *ref = base->theta + u * s;
    double delta = 0, scale = 0;
    for (int i = 0; i < rows; ++i) {
        double residual = i == 0 || loss == PERDIF_PAIRWISE ? -1.0 : 0.0;
        double change = 0;
        for (int k = 0; k < s; ++k) {
            double p = walks[(size_t)k * rows + i];
            residual += ref[k] * p;
            change += (theta[k] - ref[k]) * p;
        }
        double term = change * (2.0 * residual + change);
        delta += term;
        scale += fabs(term);
    }
    // By convexity, neither fit can improve on the other by more than
    // the other's dual gap, up to roundoff.
    double slack = 1e-12 * fmax(1.0, scale);
    if (!isfinite(delta) || delta > run->gaps[u] + slack || -delta > base->gaps[u] + slack)
        fail("Inconsistent residual difference or gap at fit %zu", run->users + 1);
    run->loss_delta += delta;
    run->max_loss_increase = fmax(run->max_loss_increase, delta);
    for (int k = 0; k < s; ++k)
        run->max_theta_delta = fmax(run->max_theta_delta, fabs(theta[k] - ref[k]));

    const double *a = run->scores + u * count, *b = base->scores + u * count;
    for (size_t i = 0; i < count; ++i) {
        double diff = fabs(a[i] - b[i]);
        if (!isfinite(diff))
            fail("Nonfinite test score");
        run->max_score_delta = fmax(run->max_score_delta, diff);
    }
    size_t ra = rank(a, count), rb = rank(b, count), shift = ra > rb ? ra - rb : rb - ra;
    run->changed_ranks += ra != rb;
    run->changed_hits += (ra <= TOP_N) != (rb <= TOP_N);
    if (shift > run->max_rank_shift)
        run->max_rank_shift = shift;
    perdif_metrics metrics;
    check(perdif_evaluate(a, count, TOP_N, &metrics));
    run->metrics.hr += metrics.hr;
    run->metrics.arhr += metrics.arhr;
    run->metrics.ndcg += metrics.ndcg;
    ++run->users;
}

static void report(const run_t *r, enum method method, double walk_s) {
    printf("solver=%s users=%zu walk_s=%.9f fit_s=%.9f score_s=%.9f compute_s=%.9f"
           " steps=%zu gap_stops=%zu fallbacks=%zu fallback_steps=%zu flat=%zu"
           " vertices=%zu mean_support=%.17g max_gap=%.17g mean_loss_delta=%.17g max_loss_increase=%.17g"
           " max_theta_delta=%.17g max_score_delta=%.17g changed_ranks=%zu changed_hits=%zu"
           " max_rank_shift=%zu hr=%.17g arhr=%.17g ndcg=%.17g\n",
           names[method], r->users, walk_s, r->fit_s, r->score_s, walk_s + r->fit_s + r->score_s,
           r->steps, r->gap_stops, r->fallbacks, r->fallback_steps, r->flat, r->vertices,
           (double)r->support / r->users, r->max_gap, r->loss_delta / r->users,
           r->max_loss_increase, r->max_theta_delta, r->max_score_delta, r->changed_ranks,
           r->changed_hits, r->max_rank_shift, r->metrics.hr / r->users,
           r->metrics.arhr / r->users, r->metrics.ndcg / r->users);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            puts("Usage: perdif_solvers -strategy={dictionary|ppr|hk} [-max_walk=1..29]\n"
                 "       [-input_dir=PATH] [-cache_dir=PATH] [-bpr_fit]\n"
                 "One worker. PERDIF_GAP_TOL defaults to 1e-8. PERDIF_SOLVER_OFFSET is 0..3.");
            return EXIT_SUCCESS;
        }
    const char *order = getenv("PERDIF_SOLVER_OFFSET"), *tol = getenv("PERDIF_GAP_TOL");
    if (order && (strlen(order) != 1 || *order < '0' || *order >= '0' + METHODS))
        fail("Invalid PERDIF_SOLVER_OFFSET");
    int offset = order ? *order - '0' : 0;
    char *end;
    double tolerance = tol ? strtod(tol, &end) : 1e-8;
    if (!isfinite(tolerance) || tolerance <= 0 || (tol && *end))
        fail("Invalid PERDIF_GAP_TOL");
    options_t o = parse_options(argc, argv, false);
    if (o.width_name || o.push_name || o.pull_name)
        fail("Use perdif_compare hardware for width and sparse kernel comparisons");
    if (o.reuse_walks)
        fail("-reuse_walks only applies to perdif_learn");
    if (o.solver_name)
        fail("-solver only applies to perdif_learn");
    if (o.k >= DIM || (o.strategy != PERDIF_DICTIONARY && o.strategy != PERDIF_PPR &&
                      o.strategy != PERDIF_HK) || o.reference || o.projection != PERDIF_PROJECTION_AUTO)
        fail("Use -strategy={dictionary|ppr|hk}, -max_walk=1..29 and automatic projection");
    dataset_t data = load_dataset(&o);
    if (data.train.count > INT_MAX)
        fail("Too many validation candidates");
    int rows = (int)data.train.count, s = (int)o.k + 1;
    int n = o.strategy == PERDIF_DICTIONARY ? DIM : GRID_POINTS;
    double B[DIM * DIM];
    if (o.strategy != PERDIF_HK)
        pd_profiles(B, s, n, false);
    if (o.strategy != PERDIF_PPR)
        pd_profiles(B + n - GRID_POINTS, s, n, true);

    perdif_workspace *workspace = NULL;
    check(perdif_workspace_create(&workspace, data.n_items, o.k));
    run_t runs[METHODS] = {0};
    size_t stride = product(s, rows);
    double *walks = allocate(product(BLOCK, stride), sizeof(double));
    for (int j = 0; j < METHODS; ++j)
        runs[j].scores = allocate(product(BLOCK, data.test.count), sizeof(double));
    double walk_s = 0;
    for (size_t m = 0; m < data.n_models; ++m) {
        const perdif_model *model = data.models[m].model;
        for (size_t first = 0; first < data.n_users; first += BLOCK) {
            size_t count = data.n_users - first < BLOCK ? data.n_users - first : BLOCK;
            perdif_query train[BLOCK], test[BLOCK];
            for (size_t u = 0; u < count; ++u) {
                train[u] = query(&data.train, first + u);
                test[u] = query(&data.test, first + u);
            }
            double start = timer();
            check(perdif_walks_batch(model, workspace, train, count, walks));
            if (o.loss == PERDIF_PAIRWISE)
                for (size_t k = 0; k < count * s; ++k) {
                    double *p = walks + k * rows;
                    for (int i = 1; i < rows; ++i)
                        p[i] = p[0] - p[i];
                }
            walk_s += timer() - start;
            for (int i = 0; i < METHODS; ++i) {
                enum method method = (i + offset) % METHODS;
                run_t *run = &runs[method];
                start = timer();
                for (size_t u = 0; u < count; ++u)
                    fit(run, method, u, walks + u * stride, rows, B, s, n, o.loss, tolerance);
                run->fit_s += timer() - start;
                start = timer();
                check(perdif_score_batch(model, workspace, test, count, run->theta, run->scores));
                run->score_s += timer() - start;
            }
            // Smoke-check the baseline against the public reduced path.
            if (!first && s < rows && s < n) {
                double theta[BLOCK * DIM], mu[BLOCK * DIM];
                check(perdif_fit_batch(model, workspace, train, count, o.strategy, o.loss, theta, mu));
                for (size_t i = 0; i < count * s; ++i)
                    if (!isfinite(theta[i]) || fabs(theta[i] - runs[BASELINE].theta[i]) > 1e-10)
                        fail("Baseline differs from perdif_fit_batch");
            }
            for (int j = 0; j < METHODS; ++j)
                for (size_t u = 0; u < count; ++u)
                    compare(&runs[j], &runs[BASELINE], u, walks + u * stride, rows, s,
                            o.loss, data.test.count);
        }
    }
    for (int j = 0; j < METHODS; ++j) {
        report(&runs[j], j, walk_s);
        free(runs[j].scores);
    }
    perdif_workspace_free(workspace);
    free(walks);
    free_dataset(&data);
    free(o.input_dir);
    free(o.output_dir);
    free(o.legacy_test);
    return EXIT_SUCCESS;
}
