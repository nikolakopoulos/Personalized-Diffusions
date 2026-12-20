// Compare both public APIs before any text formatting or metric aggregation.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cli.h"

enum { BLOCK = 8 };

typedef struct {
    double *theta, *mu, *scores;
    perdif_diagnostics diagnostics[BLOCK];
    perdif_solver solver;
    perdif_solver_info info[BLOCK];
    perdif_metrics metrics;
    perdif_projection projection;
    double fit_s, score_s, walk_s;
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

// A NULL workspace selects the scalar API. Charge the candidate gather to
// scalar scoring, so both paths deliver the same output layout.
static void measure(run_t *run, const perdif_model *model, const options_t *o,
                    const perdif_query *train, const perdif_query *test, size_t n,
                    perdif_workspace *workspace, double *catalog) {
    size_t k = o->k;
    double start = timer();
    if (o->selection) {
        if (workspace)
            check(perdif_walks_batch(model, workspace, train, n, run->scores));
        else
            for (size_t u = 0; u < n; ++u)
                check(perdif_walks(model, train[u].history, train[u].candidates, k,
                                   run->scores + u * (k + 1) * train[u].candidates.count));
        run->walk_s += timer() - start;
        return;
    }

    if (run->solver == PERDIF_SOLVER_HULL)
        check(perdif_fit_batch_with_solver(model, workspace, train, n, o->strategy, o->loss,
                                           run->theta, run->mu, run->solver, run->projection,
                                           run->diagnostics, run->info));
    else if (workspace)
        check(perdif_fit_batch_ex(model, workspace, train, n, o->strategy, o->loss,
                                  run->theta, run->mu, run->projection,
                                  o->diagnostics ? run->diagnostics : NULL));
    else
        for (size_t u = 0; u < n; ++u)
            check(perdif_fit(model, train[u].history, train[u].candidates, k, o->strategy,
                             o->loss, run->theta + u * (k + 1), run->mu + u * k));
    run->fit_s += timer() - start;

    start = timer();
    if (workspace)
        check(perdif_score_batch(model, workspace, test, n, run->theta, run->scores));
    else {
        for (size_t u = 0; u < n; ++u) {
            check(perdif_score(model, test[u].history, k, run->theta + u * (k + 1), catalog));
            perdif_items candidates = test[u].candidates;
            for (size_t i = 0; i < candidates.count; ++i)
                run->scores[u * candidates.count + i] = catalog[candidates.ids[i]];
        }
    }
    run->score_s += timer() - start;
}

static void compare(const double *a, const double *b, size_t n, double *maximum) {
    for (size_t i = 0; i < n; ++i) {
        double delta = fabs(a[i] - b[i]);
        if (!isfinite(delta))
            fail("Nonfinite comparison");
        if (delta > *maximum)
            *maximum = delta;
    }
}

static size_t rank(const double *scores, size_t count) {
    size_t position = 1;
    for (size_t i = 1; i < count; ++i)
        position += scores[i] >= scores[0];
    return position;
}

// The two optimizers can legitimately disagree. Check the returned certificates
// and report rank changes, including ones that cross the top-ten cutoff.
typedef struct {
    size_t fallbacks, transfers, changed_hits, largest_shift;
    double max_gap, max_increase;
} hull_check;

static void compare_hull(run_t runs[2], size_t u, size_t width, hull_check *stats) {
    const perdif_diagnostics *a = runs[0].diagnostics + u, *b = runs[1].diagnostics + u;
    const perdif_solver_info *info = runs[1].info + u;
    stats->transfers += info->transfers;
    for (int i = 0; i < 2; ++i) {
        const perdif_diagnostics *d = runs[i].diagnostics + u;
        if (!isfinite(d->objective) || d->objective < 0 ||
            !isfinite(d->dual_gap) || d->dual_gap < 0 ||
            !isfinite(d->feasibility) || d->feasibility < 0 || d->feasibility > 1e-12)
            fail("Invalid diagnostic or infeasible fit");
    }
    if (info->used == PERDIF_SOLVER_HULL) {
        if (b->dual_gap > 1e-12 || b->iterations != info->transfers ||
            (b->reason != PERDIF_STOP_GAP && b->reason != PERDIF_STOP_ZERO_CURVATURE))
            fail("Uncertified hull fit");
        stats->max_gap = fmax(stats->max_gap, b->dual_gap);
    } else {
        ++stats->fallbacks;
        if (info->used != PERDIF_SOLVER_PROJECTED || b->objective != a->objective ||
            b->reason != a->reason || b->iterations != a->iterations)
            fail("Projected restart disagrees with the baseline");
    }
    const double delta = b->objective - a->objective;
    // The direct sums of squares include the pairwise constant term.
    const double slack = 1e-12 * fmax(1.0, a->objective);
    if (delta > b->dual_gap + slack || -delta > a->dual_gap + slack)
        fail("Objective difference outside the two optimality bounds");
    stats->max_increase = fmax(stats->max_increase, delta);
    for (int i = 0; i < 2; ++i) {
        perdif_metrics m;
        check(perdif_evaluate(runs[i].scores + u * width, width, TOP_N, &m));
        runs[i].metrics.hr += m.hr;
        runs[i].metrics.arhr += m.arhr;
        runs[i].metrics.ndcg += m.ndcg;
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            puts("Usage: perdif_compare {learn|mselect|projection|hull} [options]\n"
                 "Compare scalar and batch results at full precision on one calling thread.\n"
                 "projection compares two batch fits with diagnostics, baseline vs auto or reuse.\n"
                 "hull compares projected and hull batch fits, allowing rank changes.\n"
                 "Data: -dataset=NAME -input_dir=PATH -cache_dir=PATH -max_walk=K\n"
                 "Fit options: -strategy={single-best|free|dictionary|ppr|hk} -bpr_fit\n"
                 "Example: perdif_compare projection -strategy=dictionary -max_walk=3\n"
                 "Except in hull mode, changed ranks or absolute errors above 1e-8 fail.");
            return EXIT_SUCCESS;
        }
    }
    bool projection = argc >= 2 && !strcmp(argv[1], "projection");
    bool hull = argc >= 2 && !strcmp(argv[1], "hull");
    if (argc < 2 || (!projection && !hull && strcmp(argv[1], "learn") && strcmp(argv[1], "mselect")))
        fail("Usage: perdif_compare {learn|mselect|projection|hull} [options]");
    bool selection = !strcmp(argv[1], "mselect");
    options_t o = parse_options(argc - 1, argv + 1, selection);
    if (o.solver_name)
        fail("-solver only applies to perdif_learn");
    if (hull && (o.reference || (o.strategy != PERDIF_DICTIONARY && o.strategy != PERDIF_PPR &&
                                 o.strategy != PERDIF_HK)))
        fail("Hull checks need a batched dictionary, ppr or hk fit");
    if (projection && (o.reference || o.projection == PERDIF_PROJECTION_BASELINE))
        fail("Choose -projection=auto or -projection=reuse to compare against baseline");
    if (projection && o.strategy == PERDIF_SINGLE_BEST)
        fail("Projection checks need a simplex fit, e.g. -strategy=dictionary");
    o.diagnostics = projection || hull;
    dataset_t data = load_dataset(&o);
    size_t width = selection ? data.train.count : data.test.count;
    size_t rows = selection ? o.k + 1 : 1;
    run_t runs[2] = {{.projection = PERDIF_PROJECTION_BASELINE}, {.projection = o.projection}};
    hull_check stats = {0};
    if (hull) {
        runs[0].projection = o.projection;
        runs[1].solver = PERDIF_SOLVER_HULL;
    }
    for (size_t i = 0; i < 2; ++i) {
        runs[i].scores = allocate(product(BLOCK, product(rows, width)), sizeof(double));
        if (!selection) {
            runs[i].theta = allocate(product(BLOCK, o.k + 1), sizeof(double));
            runs[i].mu = allocate(product(BLOCK, o.k), sizeof(double));
        }
    }
    double *catalog = selection || o.diagnostics ? NULL : allocate(data.n_items, sizeof(double));
    perdif_workspace *workspace[2] = {NULL, NULL};
    if (o.diagnostics)
        check(perdif_workspace_create(&workspace[0], data.n_items, o.k));
    check(perdif_workspace_create(&workspace[1], data.n_items, o.k));

    double theta = 0, mu = 0, scores = 0;
    size_t ranks = 0, changed = 0, stops = 0;
    double objective = 0, gap = 0, change = 0, feasibility = 0;
    for (size_t m = 0; m < data.n_models; ++m) {
        for (size_t from = 0; from < data.n_users; from += BLOCK) {
            size_t n = data.n_users - from < BLOCK ? data.n_users - from : BLOCK;
            perdif_query train[BLOCK], test[BLOCK];
            for (size_t u = 0; u < n; ++u) {
                train[u] = query(&data.train, from + u);
                if (!selection)
                    test[u] = query(&data.test, from + u);
            }
            // Alternate which path runs first on consecutive blocks.
            for (size_t pass = 0; pass < 2; ++pass) {
                size_t i = (from / BLOCK + pass) % 2;
                measure(&runs[i], data.models[m].model, &o, train, test, n,
                        workspace[i], catalog);
            }
            if (!selection) {
                compare(runs[0].theta, runs[1].theta, n * (o.k + 1), &theta);
                compare(runs[0].mu, runs[1].mu, n * o.k, &mu);
            }
            for (size_t u = 0; u < n; ++u) {
                if (hull)
                    compare_hull(runs, u, width, &stats);
                if (projection) {
                    const perdif_diagnostics *a = &runs[0].diagnostics[u];
                    const perdif_diagnostics *b = &runs[1].diagnostics[u];
                    stops += a->reason != b->reason || a->iterations != b->iterations;
                    compare(&a->objective, &b->objective, 1, &objective);
                    compare(&a->dual_gap, &b->dual_gap, 1, &gap);
                    compare(&a->max_change, &b->max_change, 1, &change);
                    compare(&a->feasibility, &b->feasibility, 1, &feasibility);
                }
                for (size_t step = selection ? 1 : 0; step < rows; ++step) {
                    size_t offset = (u * rows + step) * width;
                    double *a = runs[0].scores + offset, *b = runs[1].scores + offset;
                    compare(a, b, width, &scores);
                    size_t ra = rank(a, width), rb = rank(b, width);
                    changed += ra != rb;
                    if (hull) {
                        size_t shift = ra > rb ? ra - rb : rb - ra;
                        if (shift > stats.largest_shift)
                            stats.largest_shift = shift;
                        stats.changed_hits += (ra <= TOP_N) != (rb <= TOP_N);
                    }
                    ++ranks;
                }
            }
        }
    }

    printf("users=%zu items=%zu models=%zu k=%zu\n", data.n_users, data.n_items,
           data.n_models, o.k);
    if (projection)
        printf("reference=baseline projection=%s changed_stops=%zu max_abs_objective=%.17g "
               "max_abs_dual_gap=%.17g max_abs_change=%.17g max_abs_feasibility=%.17g\n",
               o.projection_name, stops, objective, gap, change, feasibility);
    if (hull) {
        printf("strategy=%s loss=%s transfers=%zu fallbacks=%zu max_accepted_gap=%.17g "
               "max_loss_increase=%.17g changed_hits=%zu max_rank_shift=%zu\n",
               o.strategy_name, o.loss == PERDIF_PAIRWISE ? "pairwise" : "rmse",
               stats.transfers, stats.fallbacks, stats.max_gap, stats.max_increase,
               stats.changed_hits, stats.largest_shift);
        for (int i = 0; i < 2; ++i)
            printf("solver=%s hr=%.17g arhr=%.17g ndcg=%.17g\n", i ? "hull" : "projected",
                   runs[i].metrics.hr / ranks, runs[i].metrics.arhr / ranks,
                   runs[i].metrics.ndcg / ranks);
        printf("max_abs_theta=%.17g max_abs_mu=%.17g\n", theta, mu);
    } else if (selection)
        printf("reference_walk_s=%.9f batch_walk_s=%.9f\n", runs[0].walk_s, runs[1].walk_s);
    else {
        printf("reference_fit_s=%.9f batch_fit_s=%.9f reference_score_s=%.9f batch_score_s=%.9f\n",
               runs[0].fit_s, runs[1].fit_s, runs[0].score_s, runs[1].score_s);
        printf("max_abs_theta=%.17g max_abs_mu=%.17g\n", theta, mu);
    }
    printf("scores=%zu max_abs_scores=%.17g ranks=%zu changed_ranks=%zu\n",
           product(ranks, width), scores, ranks, changed);

    perdif_workspace_free(workspace[0]);
    perdif_workspace_free(workspace[1]);
    free(catalog);
    for (size_t i = 0; i < 2; ++i) {
        free(runs[i].scores);
        free(runs[i].theta);
        free(runs[i].mu);
    }
    free_dataset(&data);
    free(o.input_dir);
    free(o.output_dir);
    free(o.legacy_test);
    if (hull)
        return EXIT_SUCCESS;
    if (projection && (stops || objective > 1e-10 || gap > 1e-10 || change > 1e-12 ||
                       feasibility > 1e-12 || theta > 1e-12 || mu > 1e-12 || scores > 1e-12))
        return EXIT_FAILURE;
    return changed || theta > 1e-8 || mu > 1e-8 || scores > 1e-8 ? EXIT_FAILURE : EXIT_SUCCESS;
}
