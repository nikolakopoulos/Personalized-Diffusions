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

    if (workspace)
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

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            puts("Usage: perdif_compare {learn|mselect|projection} [options]\n"
                 "Compare scalar and batch results at full precision on one calling thread.\n"
                 "projection compares two batch fits with diagnostics, baseline vs auto or reuse.\n"
                 "Data: -dataset=NAME -input_dir=PATH -cache_dir=PATH -max_walk=K\n"
                 "Fit options: -strategy={single-best|free|dictionary|ppr|hk} -bpr_fit\n"
                 "Example: perdif_compare projection -strategy=dictionary -max_walk=3\n"
                 "Fails on changed ranks, nonfinite values, or absolute errors above 1e-8.");
            return EXIT_SUCCESS;
        }
    }
    bool projection = argc >= 2 && !strcmp(argv[1], "projection");
    if (argc < 2 || (!projection && strcmp(argv[1], "learn") && strcmp(argv[1], "mselect")))
        fail("Usage: perdif_compare {learn|mselect|projection} [options]");
    bool selection = !strcmp(argv[1], "mselect");
    options_t o = parse_options(argc - 1, argv + 1, selection);
    if (projection && (o.reference || o.projection == PERDIF_PROJECTION_BASELINE))
        fail("Choose -projection=auto or -projection=reuse to compare against baseline");
    if (projection && o.strategy == PERDIF_SINGLE_BEST)
        fail("Projection checks need a simplex fit, e.g. -strategy=dictionary");
    o.diagnostics = projection;
    dataset_t data = load_dataset(&o);
    size_t width = selection ? data.train.count : data.test.count;
    size_t rows = selection ? o.k + 1 : 1;
    run_t runs[2] = {{.projection = PERDIF_PROJECTION_BASELINE}, {.projection = o.projection}};
    for (size_t i = 0; i < 2; ++i) {
        runs[i].scores = allocate(product(BLOCK, product(rows, width)), sizeof(double));
        if (!selection) {
            runs[i].theta = allocate(product(BLOCK, o.k + 1), sizeof(double));
            runs[i].mu = allocate(product(BLOCK, o.k), sizeof(double));
        }
    }
    double *catalog = selection || projection ? NULL : allocate(data.n_items, sizeof(double));
    perdif_workspace *workspace[2] = {NULL, NULL};
    if (projection)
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
                    changed += rank(a, width) != rank(b, width);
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
    if (selection)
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
    if (projection && (stops || objective > 1e-10 || gap > 1e-10 || change > 1e-12 ||
                       feasibility > 1e-12 || theta > 1e-12 || mu > 1e-12 || scores > 1e-12))
        return EXIT_FAILURE;
    return changed || theta > 1e-8 || mu > 1e-8 || scores > 1e-8 ? EXIT_FAILURE : EXIT_SUCCESS;
}
