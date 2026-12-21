// Compare both public APIs before any text formatting or metric aggregation.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "tiles.h"

enum { BLOCK = MAX_CHUNK };

typedef struct {
    double *theta, *mu, *scores;
    perdif_diagnostics diagnostics[BLOCK];
    perdif_solver solver;
    perdif_solver_info info[BLOCK];
    perdif_metrics metrics;
    perdif_projection projection;
    double fit_s, score_s, walk_s;
    bool reuse;
    perdif_walk_tile *tile;
    size_t tiles, walks;
    size_t applied, history, tie, shared_blocks;
} run_t;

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
    double start = seconds();
    if (o->selection) {
        if (workspace)
            check(perdif_walks_batch(model, workspace, train, n, run->scores));
        else
            for (size_t u = 0; u < n; ++u)
                check(perdif_walks(model, train[u].history, train[u].candidates, k,
                                   run->scores + u * (k + 1) * train[u].candidates.count));
        run->walk_s += seconds() - start;
        return;
    }

    if (run->reuse) {
        perdif_reuse_status reuse[BLOCK];
        if (run->tile)
            check(perdif_fit_score_tiled(run->tile, workspace, train, test, n, o->strategy, o->loss,
                                         run->theta, run->mu, run->scores, run->solver,
                                         run->projection, NULL, NULL, reuse));
        else
            check(perdif_fit_score_batch(model, workspace, train, test, n, o->strategy, o->loss,
                                         run->theta, run->mu, run->scores, run->solver,
                                         run->projection, NULL, NULL, reuse));
        run->fit_s += seconds() - start;
        bool shared = n > 1;
        for (size_t u = 0; u < n; ++u) {
            shared &= reuse[u] != PERDIF_REUSE_HISTORY &&
                      train[u].candidates.ids[0] == train[0].candidates.ids[0];
            run->applied += reuse[u] == PERDIF_REUSE_APPLIED;
            run->history += reuse[u] == PERDIF_REUSE_HISTORY;
            run->tie += reuse[u] == PERDIF_REUSE_TIE;
        }
        run->shared_blocks += shared;
        return;
    }
    if (run->solver == PERDIF_SOLVER_HULL)
        check(perdif_fit_batch_with_solver(model, workspace, train, n, o->strategy, o->loss,
                                           run->theta, run->mu, run->solver, run->projection,
                                           o->diagnostics ? run->diagnostics : NULL, run->info));
    else if (workspace)
        check(perdif_fit_batch_ex(model, workspace, train, n, o->strategy, o->loss,
                                  run->theta, run->mu, run->projection,
                                  o->diagnostics ? run->diagnostics : NULL));
    else
        for (size_t u = 0; u < n; ++u)
            check(perdif_fit(model, train[u].history, train[u].candidates, k, o->strategy,
                             o->loss, run->theta + u * (k + 1), run->mu + u * k));
    run->fit_s += seconds() - start;

    start = seconds();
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
    run->score_s += seconds() - start;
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
            puts("Usage: perdif_compare {learn|mselect|projection|hull|traversal|reuse|hardware} [options]\n"
                 "Compare scalar and batch results at full precision on one calling thread.\n"
                 "projection compares two batch fits with diagnostics, baseline vs auto or reuse.\n"
                 "hull compares projected and hull batch fits, allowing rank changes.\n"
                 "reuse compares fresh test scoring with paired training and scoring.\n"
                 "hardware compares portable eight-lane steps with -batch_width,\n"
                 "-push_kernel and -pull_kernel. Both paths use the same solver.\n"
                 "Use -reuse_tiles=N in reuse or hardware mode for cross-batch scoring.\n"
                 "traversal compares text push against the same solver with -traversal=auto\n"
                 "or pull, optionally using -cache_dir=PATH -cache_inputs and -solver=hull.\n"
                 "Data: -dataset=NAME -input_dir=PATH -cache_dir=PATH -max_walk=K\n"
                 "Use -input_threads=N to load candidates. The traversal reference stays serial.\n"
                 "Fit options: -strategy={single-best|free|dictionary|ppr|hk} -bpr_fit\n"
                 "Example: perdif_compare projection -strategy=dictionary -max_walk=3\n"
                 "Except in hull mode, changed ranks or absolute errors above 1e-8 fail.\n"
                 "Traversal, hardware and reuse check scores to 1e-12. Reuse requires identical fits.");
            return EXIT_SUCCESS;
        }
    }
    bool projection = argc >= 2 && !strcmp(argv[1], "projection");
    bool hull = argc >= 2 && !strcmp(argv[1], "hull");
    bool traversal = argc >= 2 && !strcmp(argv[1], "traversal");
    bool hardware = argc >= 2 && !strcmp(argv[1], "hardware");
    bool reuse = argc >= 2 && !strcmp(argv[1], "reuse");
    if (argc < 2 || (!projection && !hull && !traversal && !reuse && !hardware &&
                     strcmp(argv[1], "learn") &&
                     strcmp(argv[1], "mselect")))
        fail("Usage: perdif_compare {learn|mselect|projection|hull|traversal|reuse|hardware} [options]");
    bool selection = !strcmp(argv[1], "mselect");
    options_t o = parse_options(argc - 1, argv + 1, selection);
    if (!hardware && (o.width_name || o.push_name || o.pull_name))
        fail("Use perdif_compare hardware for batch widths or sparse kernels");
    if (hardware && o.reference)
        fail("Hardware checks need two batch workspaces");
    if (o.solver_name && !traversal && !reuse && !hardware)
        fail("-solver only applies to perdif_learn and perdif_compare traversal, reuse or hardware");
    if (o.reuse_tiles && !reuse && !hardware)
        fail("-reuse_tiles applies only to perdif_compare reuse, hardware and perdif_learn");
    if ((!hardware && o.reuse_walks && !o.reuse_tiles) || (reuse && o.reference))
        fail("Use perdif_compare reuse without -reuse_walks or -reference");
    if (traversal && o.reference)
        fail("Traversal checks need batched kernels");
    if (traversal && !o.traversal_name) {
        o.traversal = PERDIF_TRAVERSAL_AUTO;
        o.traversal_name = "auto";
    }
    if (hull && (o.reference || (o.strategy != PERDIF_DICTIONARY && o.strategy != PERDIF_PPR &&
                                 o.strategy != PERDIF_HK)))
        fail("Hull checks need a batched dictionary, ppr or hk fit");
    if (projection && (o.reference || o.projection == PERDIF_PROJECTION_BASELINE))
        fail("Choose -projection=auto or -projection=reuse to compare against baseline");
    if (projection && o.strategy == PERDIF_SINGLE_BEST)
        fail("Projection checks need a simplex fit, e.g. -strategy=dictionary");
    o.diagnostics = projection || hull;
    dataset_t data = load_dataset(&o);
    // Reload the baseline through the text parser, including both histories.
    // Feed each side its own queries so this also checks the binary caches.
    dataset_t reference = {0};
    if (traversal) {
        options_t base = o;
        base.cache_dir = NULL;
        base.cache_inputs = false;
        base.input_threads = 1;
        base.traversal = PERDIF_TRAVERSAL_PUSH;
        reference = load_dataset(&base);
        if (reference.n_users != data.n_users || reference.n_items != data.n_items ||
            reference.n_models != data.n_models || reference.train.count != data.train.count ||
            reference.test.count != data.test.count)
            fail("Input dimensions differ from text");
        for (size_t m = 0; m < data.n_models; ++m)
            if (strcmp(reference.models[m].name, data.models[m].name))
                fail("Item model names differ from text");
    }
    tile_plan plan = {0};
    if (o.reuse_tiles)
        plan = plan_tiles(&data, o.reuse_tiles, 1);
    else if (reuse || o.reuse_walks)
        plan.order = reuse_order(&data);
    size_t width = selection ? data.train.count : data.test.count;
    size_t rows = selection ? o.k + 1 : 1;
    run_t runs[2] = {{.projection = PERDIF_PROJECTION_BASELINE}, {.projection = o.projection}};
    hull_check stats = {0};
    if (reuse || traversal || hardware) {
        runs[0].projection = o.projection;
        runs[0].solver = runs[1].solver = o.solver;
    }
    if (hardware) {
        runs[0].reuse = runs[1].reuse = o.reuse_walks;
        printf("reference=portable8 batch_width=%s push=%s pull=%s available=%s tiles=%zu\n",
               o.width_name ? o.width_name : "8", o.push_name ? o.push_name : "auto",
               o.pull_name ? o.pull_name : "auto", perdif_sparse_backend(), o.reuse_tiles);
    }
    if (reuse) {
        runs[1].reuse = true;
        printf("reference=fresh traversal=%s solver=%s strategy=%s loss=%s\n",
               o.traversal_name ? o.traversal_name : "push", o.solver_name ? o.solver_name : "projected",
               o.strategy_name, o.loss == PERDIF_PAIRWISE ? "pairwise" : "rmse");
    }
    if (traversal) {
        if (o.input_threads)
            printf("reference_input_threads=1 input_threads=%zu cache_inputs=%d\n",
                   o.input_threads, o.cache_inputs);
        printf("reference=text-push traversal=%s solver=%s strategy=%s loss=%s\n",
               o.traversal_name, o.solver_name ? o.solver_name : "projected",
               o.strategy_name, o.loss == PERDIF_PAIRWISE ? "pairwise" : "rmse");
    }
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
    bool both_batched = traversal || reuse || hardware || o.diagnostics;
    double *catalog = selection || both_batched ? NULL : allocate(data.n_items, sizeof(double));
    perdif_workspace *workspace[2] = {NULL, NULL};
    size_t chunk = hardware ? batch_chunk(&o, data.n_items) : CHUNK;
    if (hardware)
        check(perdif_workspace_create_ex(&workspace[0], data.n_items, o.k, CHUNK,
                                         PERDIF_KERNEL_PORTABLE, PERDIF_KERNEL_PORTABLE));
    else if (both_batched)
        check(perdif_workspace_create(&workspace[0], data.n_items, o.k));
    check(perdif_workspace_create_ex(&workspace[1], data.n_items, o.k, o.batch_width,
                                     o.push_kernel, o.pull_kernel));

    double theta = 0, mu = 0, scores = 0;
    size_t ranks = 0, changed = 0, stops = 0;
    double objective = 0, gap = 0, change = 0, feasibility = 0;
    for (size_t m = 0; m < data.n_models; ++m) {
        size_t job = 0, block_index = 0, end = plan.jobs ? 0 : data.n_users;
        for (size_t from = 0; from < data.n_users;) {
            if (from == end) {
                const tile_job *next = &plan.jobs[job++];
                end = next->end;
                for (size_t i = hardware ? 0 : 1; i < 2 && next->seeds.count; ++i) {
                    double start = seconds();
                    check(perdif_walk_tile_create(&runs[i].tile, data.models[m].model,
                                                  workspace[i], next->seeds));
                    runs[i].fit_s += seconds() - start;
                    ++runs[i].tiles;
                    runs[i].walks += next->seeds.count;
                }
            }
            size_t n = end - from < chunk ? end - from : chunk;
            // Alternate which path runs first on consecutive blocks.
            for (size_t pass = 0; pass < 2; ++pass) {
                size_t i = (block_index + pass) % 2;
                const dataset_t *input = traversal && !i ? &reference : &data;
                perdif_query train[BLOCK], test[BLOCK];
                for (size_t u = 0; u < n; ++u) {
                    size_t user = plan.order ? plan.order[from + u] : from + u;
                    train[u] = query(&input->train, user);
                    if (!selection)
                        test[u] = query(&input->test, user);
                }
                measure(&runs[i], input->models[m].model, &o, train, test, n,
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
            ++block_index;
            from += n;
            if (from == end) {
                for (size_t i = 0; i < 2; ++i) {
                    perdif_walk_tile_free(runs[i].tile);
                    runs[i].tile = NULL;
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
    } else if (hardware) {
        printf("max_abs_theta=%.17g max_abs_mu=%.17g\n", theta, mu);
    } else if (reuse) {
        printf("applied=%zu history=%zu tie=%zu ", runs[1].applied, runs[1].history, runs[1].tie);
        if (o.reuse_tiles)
            printf("tiles=%zu walks=%zu ", runs[1].tiles, runs[1].walks);
        else
            printf("shared_blocks=%zu ", runs[1].shared_blocks);
        printf("fresh_s=%.9f reuse_s=%.9f\n", runs[0].fit_s + runs[0].score_s, runs[1].fit_s);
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
    free_tiles(&plan);
    free(catalog);
    for (size_t i = 0; i < 2; ++i) {
        free(runs[i].scores);
        free(runs[i].theta);
        free(runs[i].mu);
    }
    if (traversal)
        free_dataset(&reference);
    free_dataset(&data);
    free(o.input_dir);
    free(o.output_dir);
    free(o.legacy_test);
    if (hull)
        return EXIT_SUCCESS;
    if (reuse)
        return changed || theta != 0 || mu != 0 || scores > 1e-12 ? EXIT_FAILURE : EXIT_SUCCESS;
    if (traversal || hardware)
        return changed || theta > 1e-12 || mu > 1e-12 || scores > 1e-12 ? EXIT_FAILURE : EXIT_SUCCESS;
    if (projection && (stops || objective > 1e-10 || gap > 1e-10 || change > 1e-12 ||
                       feasibility > 1e-12 || theta > 1e-12 || mu > 1e-12 || scores > 1e-12))
        return EXIT_FAILURE;
    return changed || theta > 1e-8 || mu > 1e-8 || scores > 1e-8 ? EXIT_FAILURE : EXIT_SUCCESS;
}
