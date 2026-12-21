// Only the installed header is needed. Run assertions in release builds too.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <perdif/perdif.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OK(call) assert((call) == PERDIF_OK)
#define INVALID(call) assert((call) == PERDIF_INVALID_ARGUMENT)
#define ITEMS(...) ((perdif_items){(uint64_t[]){__VA_ARGS__}, \
                    sizeof((uint64_t[]){__VA_ARGS__}) / sizeof(uint64_t)})

static void near(double x, double expected) {
    assert(fabs(x - expected) < 1e-12);
}

static perdif_model *example_model(void) {
    // Source 0 has two parallel edges to 1. Source 1 sends half its mass
    // back and keeps half. Item 2 is isolated. Inputs die on return.
    uint64_t offsets[] = {0, 2, 3, 3}, columns[] = {1, 1, 0};
    double weights[] = {0.75, 1.25, 1};
    perdif_model *m = NULL;
    OK(perdif_model_create(&m, 3, 3, offsets, columns, weights));
    return m;
}

static void test_graph(void) {
    perdif_model *m = example_model();
    assert(perdif_model_size(m) == 3);
    double walks[4 * 3], scores[3];
    const double theta[] = {0.1, 0.2, 0.3, 0.4};
    OK(perdif_walks(m, ITEMS(0), ITEMS(0, 1, 2), 3, walks));
    const double expected[] = {1, 0, 0,  0, 1, 0,  0.5, 0.5, 0,  0.25, 0.75, 0};
    for (size_t i = 0; i < 12; ++i)
        near(walks[i], expected[i]);
    OK(perdif_score(m, ITEMS(0), 3, theta, scores));
    near(scores[0], 0.35);
    near(scores[1], 0.65);
    near(scores[2], 0);
    OK(perdif_score(m, ITEMS(0, 2), 0, (double[]){1}, scores));
    near(scores[0], 0.5);
    near(scores[2], 0.5);
    perdif_model_free(m);

    OK(perdif_model_create(&m, 3, 0, (uint64_t[]){0, 0, 0, 0}, NULL, NULL));
    OK(perdif_score(m, ITEMS(1), 3, theta, scores));
    near(scores[1], 1);
    perdif_model_free(m);
}

static void test_joint_walk(void) {
    perdif_model *m = example_model(), *joint = NULL;
    const perdif_items users[] = {ITEMS(0, 1), ITEMS(1)};
    INVALID(perdif_model_bipartite(NULL, m, 2, users, 0.2));
    INVALID(perdif_model_bipartite(&joint, NULL, 2, users, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 0, users, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, SIZE_MAX, users, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 2, NULL, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 2, users, 1.1));
    INVALID(perdif_model_bipartite(&joint, m, 2, users, NAN));
    INVALID(perdif_model_bipartite(&joint, m, 1, (perdif_items[]){{NULL, 1}}, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 1, (perdif_items[]){ITEMS(0, 1, 2, 3)}, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 1, (perdif_items[]){ITEMS(3)}, 0.2));
    INVALID(perdif_model_bipartite(&joint, m, 1, (perdif_items[]){ITEMS(1, 1)}, 0.2));
    assert(!joint);
    OK(perdif_model_bipartite(&joint, m, 2, users, 0.2));
    perdif_model_free(m);
    assert(perdif_model_size(joint) == 5);
    for (uint64_t i = 0; i < 5; ++i) {
        double scores[5], sum = 0;
        const double one_step[] = {0, 1};
        OK(perdif_score(joint, ITEMS(i), 1, one_step, scores));
        for (size_t j = 0; j < 5; ++j) {
            assert(scores[j] >= 0);
            sum += scores[j];
        }
        near(sum, 1);
        if (i == 0) {
            near(scores[0], 0.8);
            near(scores[2], 0.1);
            near(scores[3], 0.1);
        }
        if (i == 3) {
            near(scores[0], 0.1);
            near(scores[1], 0.1);
            near(scores[2], 0.4);
            near(scores[3], 0.4);
        }
        if (i == 4)
            near(scores[4], 1);
    }
    perdif_model_free(joint);
}

static void check_continuation(const double *theta, const double *mu, size_t k) {
    double tail = 1;
    for (size_t step = 0; step < k; ++step) {
        double continuation = mu[k - 1 - step];
        assert(continuation >= 0 && continuation <= 1);
        near(theta[step], tail * (1 - continuation));
        tail *= continuation;
    }
    near(theta[k], tail);
}

static void test_fit(void) {
    perdif_model *m = example_model();
    double theta[4], mu[3];
    for (int strategy = PERDIF_FREE; strategy <= PERDIF_DICTIONARY; ++strategy) {
        for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
            OK(perdif_fit(m, ITEMS(0), ITEMS(1, 2), 3, strategy, loss, theta, mu));
            check_continuation(theta, mu, 3);
            if (strategy == PERDIF_SINGLE_BEST) {
                near(theta[1], 1);
                near(mu[0], 0);
            }
        }
    }
    // Target tied with the other item, but only rank 1 qualifies.
    perdif_metrics metrics;
    double scores[] = {0.25, 0.25, 0.10};
    OK(perdif_evaluate(scores, 3, 1, &metrics));
    near(metrics.hr + metrics.arhr + metrics.ndcg, 0);
    OK(perdif_evaluate(scores, 3, 2, &metrics));
    near(metrics.hr, 1);
    near(metrics.arhr, 0.5);
    near(metrics.ndcg, 1.0 / log2(3.0));
    perdif_model_free(m);
}

static void test_batch_scoring(size_t k) {
    // Two full eight-request blocks and a single-request tail. The first
    // query omits node 1, but paths through it still contribute to node 0.
    enum { users = 17, width = 4, max_k = 31 };
    const perdif_query cases[] = {
        {ITEMS(2, 0), ITEMS(0, 2, 2, 0)},
        {ITEMS(1), ITEMS(1, 0, 2, 0)},
        {ITEMS(0), ITEMS(2, 1, 0, 1)},
    };
    const size_t lengths[] = {k, 0, k / 2};
    perdif_query q[users], all[users];
    double theta[users * (max_k + 1)] = {0}, walks[users * (max_k + 1) * width];
    double scores[users * width], catalog[users * 3];
    perdif_model *m = example_model();
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, 3, k));
    for (size_t u = 0; u < users; ++u) {
        q[u] = cases[u % 3];
        all[u] = (perdif_query){q[u].history, {NULL, 0}};
        double *row = theta + u * (k + 1);
        row[0] = 0.25;
        row[lengths[u % 3]] += 0.75;
    }
    OK(perdif_walks_batch(m, w, q, users, walks));
    OK(perdif_score_batch(m, w, q, users, theta, scores));
    OK(perdif_score_batch(m, w, all, users, theta, catalog));
    for (size_t u = 0; u < users; ++u) {
        double expected[(max_k + 1) * width], full[3];
        OK(perdif_walks(m, q[u].history, q[u].candidates, k, expected));
        OK(perdif_score(m, q[u].history, k, theta + u * (k + 1), full));
        for (size_t j = 0; j < (k + 1) * width; ++j)
            near(walks[u * (k + 1) * width + j], expected[j]);
        for (size_t j = 0; j < width; ++j)
            near(scores[u * width + j], full[q[u].candidates.ids[j]]);
        for (size_t j = 0; j < 3; ++j)
            near(catalog[u * 3 + j], full[j]);
    }
    if (!k)
        INVALID(perdif_fit_batch(m, w, q, users, PERDIF_FREE, PERDIF_RMSE, scores, NULL));
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_batch_fit(void) {
    // Reuse a workspace across both dictionary paths and both losses.
    // Repeated negatives count independently. Item 2 is an isolated seed.
    enum { users = 11, k = 3 };
    const perdif_query cases[] = {
        {ITEMS(0), ITEMS(1, 2, 2, 2, 2)},
        {ITEMS(1), ITEMS(0, 2, 2, 2, 2)},
        {ITEMS(2), ITEMS(0, 1, 1, 1, 1)},
        {ITEMS(0), ITEMS(2, 1, 1, 1, 1)},
    };
    perdif_query q[users];
    double theta[users * (k + 1)], mu[users * k];
    perdif_model *m = example_model();
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, 3, k));
    for (int strategy = PERDIF_FREE; strategy <= PERDIF_DICTIONARY; ++strategy) {
        for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
            for (size_t width = 2; width <= 5; width += 3) {
                for (size_t u = 0; u < users; ++u) {
                    q[u] = cases[u % 4];
                    q[u].candidates.count = width;
                }
                OK(perdif_fit_batch(m, w, q, users, strategy, loss, theta, mu));
                perdif_diagnostics baseline[users], diag[users];
                double other[users * (k + 1)];
                OK(perdif_fit_batch_ex(m, w, q, users, strategy, loss, other, NULL,
                                       PERDIF_PROJECTION_BASELINE, baseline));
                for (int mode = PERDIF_PROJECTION_AUTO; mode <= PERDIF_PROJECTION_REUSE; ++mode) {
                    OK(perdif_fit_batch_ex(m, w, q, users, strategy, loss, other, NULL, mode, diag));
                    for (size_t i = 0; i < users * (k + 1); ++i)
                        assert(fabs(theta[i] - other[i]) < 1e-12);
                    for (size_t u = 0; u < users; ++u) {
                        assert(!baseline[u].projections_reused);
                        assert(diag[u].reason == baseline[u].reason);
                        assert(diag[u].iterations == baseline[u].iterations);
                        assert(!diag[u].iterations || diag[u].projections_reused < diag[u].iterations);
                        assert(fabs(diag[u].dual_gap - baseline[u].dual_gap) < 1e-12);
                        assert(fabs(diag[u].objective - baseline[u].objective) < 1e-12);
                    }
                }
                for (size_t u = 0; u < users; ++u) {
                    double t[k + 1], c[k];
                    OK(perdif_fit(m, q[u].history, q[u].candidates, k, strategy, loss, t, c));
                    for (size_t j = 0; j <= k; ++j)
                        assert(fabs(theta[u * (k + 1) + j] - t[j]) < 1e-8);
                    for (size_t j = 0; j < k; ++j)
                        assert(fabs(mu[u * k + j] - c[j]) < 1e-8);
                }
            }
        }
    }
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_traversal(void) {
    // Source 0 has a self-loop and nonadjacent parallel edges. Sinks 4 and 5
    // collect mass from several sources, while item 6 is completely isolated.
    enum { n = 7, edges = 11, users = 11, k = 5 };
    const uint64_t offsets[] = {0, 4, 7, 8, 11, 11, 11, 11};
    const uint64_t ids[] = {2, 1, 0, 2, 5, 4, 3, 4, 4, 5, 2};
    const double weights[] = {3, 2, 0.5, 1, 2, 3, 2, 4, 1, 4, 2};
    perdif_model *legacy;
    OK(perdif_model_create(&legacy, n, edges, offsets, ids, weights));
    perdif_model *m = legacy;
    INVALID(perdif_model_create_ex(&m, n, edges, offsets, ids, weights, (perdif_traversal)-1));
    assert(!m);
    INVALID(perdif_model_create_ex(&m, 1, 1, (uint64_t[]){0, 1}, (uint64_t[]){1},
                                   (double[]){1}, PERDIF_TRAVERSAL_PULL));
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, n, k));

    // A sparse full block followed by a dense scalar or three-lane tail.
    const perdif_items sparse[] = {ITEMS(0), ITEMS(6)};
    const perdif_items tail[] = {ITEMS(0, 1, 2, 3), ITEMS(1, 3), ITEMS(0, 1, 2, 3, 6)};
    const perdif_items all = ITEMS(4, 0, 2, 1, 5, 3, 6), held_out = ITEMS(4, 5, 5);
    perdif_query query[users], fit[users];
    for (size_t i = 0; i < users; ++i) {
        perdif_items h = i < 8 ? sparse[i % 2] : tail[i - 8];
        query[i] = (perdif_query){h, all};
        fit[i] = (perdif_query){h, held_out};
    }
    double walks[users * (k + 1) * n], theta[users * (k + 1)], scores[users * n];
    double actual[users * (k + 1) * n];
    for (size_t count = 9; count <= users; count += 2) {
        OK(perdif_walks_batch(legacy, w, query, count, walks));
        OK(perdif_fit_batch(legacy, w, fit, count, PERDIF_DICTIONARY, PERDIF_RMSE, theta, NULL));
        OK(perdif_score_batch(legacy, w, query, count, theta, scores));
        for (int mode = PERDIF_TRAVERSAL_PUSH; mode <= PERDIF_TRAVERSAL_AUTO; ++mode) {
            OK(perdif_model_create_ex(&m, n, edges, offsets, ids, weights, mode));
            OK(perdif_walks_batch(m, w, query, count, actual));
            for (size_t i = 0; i < count * (k + 1) * n; ++i)
                near(actual[i], walks[i]);
            OK(perdif_fit_batch(m, w, fit, count, PERDIF_DICTIONARY, PERDIF_RMSE, actual, NULL));
            for (size_t i = 0; i < count * (k + 1); ++i)
                near(actual[i], theta[i]);
            OK(perdif_score_batch(m, w, query, count, theta, actual));
            for (size_t i = 0; i < count * n; ++i)
                near(actual[i], scores[i]);
            perdif_model_free(m);
        }
    }
    // With no edges the incoming index may have no payload at all.
    OK(perdif_model_create_ex(&m, n, 0, (uint64_t[n + 1]){0}, NULL, NULL, PERDIF_TRAVERSAL_PULL));
    OK(perdif_walks_batch(m, w, query, users, actual));
    for (size_t i = 0; i < users; ++i) {
        const double *first = actual + i * (k + 1) * n;
        for (size_t j = n; j < (k + 1) * n; ++j)
            near(first[j], first[j % n]);
    }
    perdif_model_free(m);
    perdif_model_free(legacy);
    perdif_workspace_free(w);
}

static void check_both_directions(const perdif_model *m, size_t a, size_t b, double mass) {
    const perdif_query q[] = {{ITEMS(a), ITEMS(b)}, {ITEMS(b), ITEMS(a)}};
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, perdif_model_size(m), 1));
    double batch[4], scalar[2];
    OK(perdif_walks_batch(m, w, q, 2, batch));
    for (size_t i = 0; i < 2; ++i) {
        OK(perdif_walks(m, q[i].history, q[i].candidates, 1, scalar));
        near(scalar[1], mass);
        near(batch[2 * i + 1], mass);
    }
    perdif_workspace_free(w);
}

static void test_edge_ids(size_t last) {
    // A two-cycle between the last two items, straddling the 16-bit limit
    // either in the item graph itself or after prepending a user.
    const size_t n = last + 1;
    uint64_t *offsets = calloc(n + 1, sizeof(*offsets));
    assert(offsets);
    offsets[last] = 1;
    offsets[n] = 2;
    const uint64_t ids[] = {last, last - 1};
    const double weights[] = {1, 1};
    for (int mode = PERDIF_TRAVERSAL_PUSH; mode <= PERDIF_TRAVERSAL_PULL; ++mode) {
        perdif_model *m;
        OK(perdif_model_create_ex(&m, n, 2, offsets, ids, weights, mode));
        check_both_directions(m, last - 1, last, 1);
        if (mode == PERDIF_TRAVERSAL_PUSH) {
            perdif_model *joint;
            const perdif_items user = ITEMS(last);
            OK(perdif_model_bipartite(&joint, m, 1, &user, 0.5));
            check_both_directions(joint, last, last + 1, 0.5);
            check_both_directions(joint, 0, last + 1, 0.5);
            perdif_model_free(joint);
        }
        perdif_model_free(m);
    }
    free(offsets);
}

static void test_hull_fit(size_t k) {
    // Item 0 splits mass between two absorbing items. Item 3 cannot reach
    // either. K=1 uses the walk Gram, K=31 the explicit profile design.
    enum { users = 9, max_k = 31 };
    const uint64_t offsets[] = {0, 2, 2, 2, 2}, ids[] = {1, 2};
    const double weights[] = {5, 7};
    const perdif_query reachable = {ITEMS(0), ITEMS(1, 2, 2)};
    const perdif_query isolated = {ITEMS(3), ITEMS(1, 2, 2)};
    perdif_query q[users];
    for (size_t i = 0; i < users; ++i)
        q[i] = i % 3 == 2 ? isolated : reachable;
    perdif_model *m;
    perdif_workspace *w;
    OK(perdif_model_create(&m, 4, 2, offsets, ids, weights));
    OK(perdif_workspace_create(&w, 4, k));
    double theta[users * (max_k + 1)], other[users * (max_k + 1)], mu[users * max_k];
    perdif_diagnostics d[users];
    perdif_solver_info info[users];
    for (int strategy = PERDIF_PPR; strategy <= PERDIF_DICTIONARY; ++strategy) {
        for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
            OK(perdif_fit_batch_with_solver(m, w, q, users, strategy, loss, theta, mu,
                                            PERDIF_SOLVER_HULL, PERDIF_PROJECTION_AUTO, d, info));
            for (size_t i = 0; i < users; ++i) {
                const double *t = theta + i * (k + 1);
                check_continuation(t, mu + i * k, k);
                assert(info[i].used == PERDIF_SOLVER_HULL);
                assert(d[i].iterations == info[i].transfers && !d[i].projections_reused);
                assert(d[i].max_change >= 0 && d[i].max_change <= 1);
                assert((d[i].max_change > 0) == (info[i].transfers > 0));
                assert(d[i].dual_gap >= 0 && d[i].dual_gap <= 1e-12);
                assert(d[i].feasibility >= 0 && d[i].feasibility <= 1e-12);
                if (i % 3 == 2) {
                    assert(d[i].reason == PERDIF_STOP_ZERO_CURVATURE && !info[i].transfers);
                    near(d[i].objective, loss == PERDIF_RMSE ? 1 : 3);
                    continue;
                }
                // With z the total positive-step weight, the target has
                // score 5z/12 and each duplicate negative has score 7z/12.
                double z = 1 - t[0], pos = 5 * z / 12 - 1;
                double neg = loss == PERDIF_RMSE ? 7 * z / 12 : -2 * z / 12 - 1;
                near(d[i].objective, pos * pos + 2 * neg * neg);
                assert(d[i].reason == PERDIF_STOP_GAP);
                // Clamp the stationary point to the profile family's interval.
                // For HK at K=31, truncating exp(1) is below double precision.
                double optimum = loss == PERDIF_RMSE ? 60.0 / 123 : 12.0 / 33;
                if (strategy == PERDIF_HK)
                    optimum = k == 1 ? 0.5 : 1 - exp(-1.0);
                if (strategy == PERDIF_PPR && k == 1) {
                    double alpha = 0.01 + 14.0 / 17;
                    optimum = fmin(optimum, alpha / (1 + alpha));
                }
                near(z, optimum);
                if (strategy == PERDIF_DICTIONARY)
                    assert(info[i].transfers > 0);
            }

            // Switching solvers on the same prepared workspace must preserve
            // the default fit, including the uniform mixture on a zero design.
            OK(perdif_fit_batch_with_solver(m, w, q, users, strategy, loss, other, NULL,
                                            PERDIF_SOLVER_PROJECTED, PERDIF_PROJECTION_AUTO,
                                            NULL, info));
            for (size_t i = 0; i < users; ++i) {
                assert(info[i].used == PERDIF_SOLVER_PROJECTED && !info[i].transfers);
                if (i % 3 == 2)
                    for (size_t j = i * (k + 1); j < (i + 1) * (k + 1); ++j)
                        near(theta[j], other[j]);
            }
            double standard[users * (max_k + 1)];
            OK(perdif_fit_batch(m, w, q, users, strategy, loss, standard, NULL));
            for (size_t j = 0; j < users * (k + 1); ++j)
                near(standard[j], other[j]);

            // Reporting and the fallback policy must not change successful fits.
            for (int mode = PERDIF_PROJECTION_AUTO; mode <= PERDIF_PROJECTION_REUSE; ++mode) {
                perdif_diagnostics *diag = mode == PERDIF_PROJECTION_REUSE ? d : NULL;
                perdif_solver_info *record = mode == PERDIF_PROJECTION_AUTO ? info : NULL;
                OK(perdif_fit_batch_with_solver(m, w, q, users, strategy, loss, other, NULL,
                                                PERDIF_SOLVER_HULL, mode, diag, record));
                for (size_t j = 0; j < users * (k + 1); ++j)
                    near(theta[j], other[j]);
                if (record)
                    assert(record[0].used == PERDIF_SOLVER_HULL);
                if (diag)
                    assert(diag[0].reason == PERDIF_STOP_GAP);
            }
        }
    }
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_fit_score(int tiled) {
    // Two histories have the same size as the expected update, but one drops
    // a seed and one adds the wrong item. The last query is a singleton tail.
    enum { users = 9, n = 8, k = 3, r = 4 };
    const perdif_query a = {ITEMS(0, 1), ITEMS(2, 3, 3)};
    const perdif_query b = {ITEMS(2), ITEMS(3, 6, 7)};
    const perdif_query train[users] = {a, a, b, a, a, a, b, a, a};
    const perdif_query test[users] = {
        {ITEMS(2, 1, 0), ITEMS(3, 4, 4, 0)},
        {ITEMS(0, 1, 3), ITEMS(6, 1, 2, 0)},
        {ITEMS(2, 3), ITEMS(3, 4, 5, 3)},
        {ITEMS(0, 2, 4), ITEMS(7, 6, 2, 4)},
        {ITEMS(1, 0, 2), ITEMS(6, 0, 7, 7)},
        {ITEMS(0, 2, 1), ITEMS(4, 5, 2, 1)},
        {ITEMS(2), ITEMS(0, 3, 4, 5)},
        {ITEMS(1, 2, 0), ITEMS(2, 5, 5, 4)},
        {ITEMS(0, 2, 1), ITEMS(3, 4, 5, 5)},
    };
    const perdif_reuse_status expected[users] = {
        PERDIF_REUSE_APPLIED, PERDIF_REUSE_HISTORY, PERDIF_REUSE_APPLIED,
        PERDIF_REUSE_HISTORY, PERDIF_REUSE_TIE, PERDIF_REUSE_TIE,
        PERDIF_REUSE_HISTORY, PERDIF_REUSE_APPLIED, PERDIF_REUSE_APPLIED,
    };
    // Nodes 4 and 5 are unreachable. Nodes 6 and 7 tie at a positive score
    // or differ by a few ulps. Only the ordinary scoring path decides rank.
    const uint64_t offsets[] = {0, 2, 4, 5, 7, 7, 7, 7, 7}, ids[] = {2, 3, 6, 7, 3, 6, 7};
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, n, k));
    for (int mode = PERDIF_TRAVERSAL_PUSH; mode <= PERDIF_TRAVERSAL_AUTO; ++mode) {
        perdif_model *m;
        const double weights[] = {4, 1, 2, 2 + mode * 1e-14, 1 + mode, 1, 1};
        OK(perdif_model_create_ex(&m, n, 7, offsets, ids, weights, mode));
        perdif_walk_tile *tile = NULL;
        if (tiled)
            OK(perdif_walk_tile_create(&tile, m, w, ITEMS(3, 2)));
        for (int solver = PERDIF_SOLVER_PROJECTED; solver <= PERDIF_SOLVER_HULL; ++solver) {
            for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
                double theta[users * (k + 1)], mu[users * k], scores[users * r];
                double t[users * (k + 1)], c[users * k], fresh[users * r];
                perdif_diagnostics diag[users], d[users];
                perdif_solver_info info[users], record[users];
                perdif_reuse_status reuse[users];
                OK(perdif_fit_batch_with_solver(m, w, train, users, PERDIF_DICTIONARY, loss,
                                                t, c, solver, PERDIF_PROJECTION_AUTO, d, record));
                OK(perdif_score_batch(m, w, test, users, t, fresh));
                if (tiled)
                    OK(perdif_fit_score_tiled(tile, w, train, test, users, PERDIF_DICTIONARY, loss,
                                              theta, mu, scores, solver, PERDIF_PROJECTION_AUTO,
                                              diag, info, reuse));
                else
                    OK(perdif_fit_score_batch(m, w, train, test, users, PERDIF_DICTIONARY, loss,
                                              theta, mu, scores, solver, PERDIF_PROJECTION_AUTO,
                                              diag, info, reuse));
                for (size_t i = 0; i < users * (k + 1); ++i)
                    assert(theta[i] == t[i]);
                for (size_t i = 0; i < users * k; ++i)
                    assert(mu[i] == c[i]);
                for (size_t i = 0; i < users; ++i) {
                    assert(reuse[i] == expected[i]);
                    assert(info[i].used == record[i].used && info[i].transfers == record[i].transfers);
                    assert(diag[i].reason == d[i].reason && diag[i].iterations == d[i].iterations);
                    assert(diag[i].objective == d[i].objective && diag[i].dual_gap == d[i].dual_gap);
                    for (size_t j = i * r; j < (i + 1) * r; ++j) {
                        near(scores[j], fresh[j]);
                        assert((scores[j] >= scores[i * r]) == (fresh[j] >= fresh[i * r]));
                        if (reuse[i] != PERDIF_REUSE_APPLIED)
                            assert(scores[j] == fresh[j]);
                    }
                }
                // Change the candidate width and omit all optional outputs.
                perdif_query single = {test[0].history, ITEMS(3)};
                if (tiled)
                    OK(perdif_fit_score_tiled(tile, w, train, &single, 1, PERDIF_DICTIONARY, loss,
                                              theta, NULL, scores, solver, PERDIF_PROJECTION_AUTO,
                                              NULL, NULL, NULL));
                else
                    OK(perdif_fit_score_batch(m, w, train, &single, 1, PERDIF_DICTIONARY, loss,
                                              theta, NULL, scores, solver, PERDIF_PROJECTION_AUTO,
                                              NULL, NULL, NULL));
                near(scores[0], fresh[0]);
            }
        }
        perdif_walk_tile_free(tile);
        perdif_model_free(m);
    }
    perdif_workspace_free(w);
}

static void test_shared_seed(void) {
    // The chain 0 -> ... -> 8 makes the best length the distance to 4.
    // Seed 9 is isolated, so the first user chooses length zero. All eight
    // users add item 4, but each must sample its walk at their own length.
    enum { users = 8, k = 4, r = 3 };
    const uint64_t offsets[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8};
    const uint64_t ids[] = {1, 2, 3, 4, 5, 6, 7, 8};
    const double weights[] = {1, 1, 1, 1, 1, 1, 1, 1};
    const perdif_items cv = ITEMS(4, 8);
    const perdif_query train[users] = {
        {ITEMS(9), cv}, {ITEMS(3), cv}, {ITEMS(2), cv}, {ITEMS(1), cv},
        {ITEMS(0), cv}, {ITEMS(3, 9), cv}, {ITEMS(2, 9), cv}, {ITEMS(0, 9), cv},
    };
    const perdif_query test[users] = {
        {ITEMS(4, 9), ITEMS(5, 4, 9)}, {ITEMS(3, 4), ITEMS(5, 0, 1)},
        {ITEMS(4, 2), ITEMS(9, 6, 4)}, {ITEMS(1, 4), ITEMS(7, 2, 3)},
        {ITEMS(0, 4), ITEMS(9, 4, 8)}, {ITEMS(9, 4, 3), ITEMS(0, 9, 5)},
        {ITEMS(4, 9, 2), ITEMS(1, 6, 4)}, {ITEMS(0, 9, 4), ITEMS(8, 3, 2)},
    };
    const size_t best[users] = {0, 1, 2, 3, 4, 1, 2, 4};
    perdif_model *m;
    perdif_workspace *w;
    OK(perdif_model_create(&m, 10, 8, offsets, ids, weights));
    OK(perdif_workspace_create(&w, 10, k));
    double theta[users * (k + 1)], fitted[users * (k + 1)], scores[users * r], fresh[users * r];
    perdif_reuse_status reuse[users];
    OK(perdif_fit_batch(m, w, train, users, PERDIF_SINGLE_BEST, PERDIF_RMSE, fitted, NULL));
    OK(perdif_score_batch(m, w, test, users, fitted, fresh));
    OK(perdif_fit_score_batch(m, w, train, test, users, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                              theta, NULL, scores, PERDIF_SOLVER_PROJECTED, PERDIF_PROJECTION_AUTO,
                              NULL, NULL, reuse));
    for (size_t i = 0; i < users; ++i) {
        assert(reuse[i] == PERDIF_REUSE_APPLIED);
        assert(theta[i * (k + 1) + best[i]] == 1);
        for (size_t t = i * (k + 1); t < (i + 1) * (k + 1); ++t)
            assert(theta[t] == fitted[t]);
        for (size_t j = i * r; j < (i + 1) * r; ++j)
            near(scores[j], fresh[j]);
    }
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_walk_tile(perdif_traversal traversal, size_t width, perdif_kernel kernel) {
    // Ten sources on a directed cycle span two groups. Vary the optimal
    // length for the same source in later user batches. Item 10 is isolated.
    enum { n = 11, k = 4, users = 19 };
    const uint64_t offsets[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10};
    const uint64_t edges[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 0};
    const double weights[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t sources[] = {8, 3, 6, 4, 7, 2, 9, 1, 5, 0};
    perdif_model *m;
    perdif_workspace *w;
    perdif_walk_tile *tile;
    OK(perdif_model_create_ex(&m, n, 10, offsets, edges, weights, traversal));
    OK(perdif_workspace_create_ex(&w, n, k, width, kernel, kernel));
    OK(perdif_walk_tile_create(&tile, m, w, (perdif_items){sources, 10}));
    // Neither the caller's ID list nor the constructor's scratch is retained.
    memset(sources, 0, sizeof(sources));
    perdif_workspace_free(w);
    perdif_query train[users], test[users];
    uint64_t full[users][2], cv[users][2], candidates[users][2];
    for (size_t u = 0; u < users; ++u) {
        size_t v = u % 10, step = u / 4;
        full[u][0] = cv[u][0] = v;
        full[u][1] = step ? (v + 10 - step) % 10 : 10;
        cv[u][1] = step ? 10 : (v + 1) % 10;
        candidates[u][0] = (v + step) % 10;
        candidates[u][1] = (v + step + 1) % 10;
        train[u] = (perdif_query){{full[u] + 1, 1}, {cv[u], 2}};
        test[u] = (perdif_query){{full[u], 2}, {candidates[u], 2}};
    }
    // Compare paired scoring with and without a tile to an independent
    // eight-lane portable fit and fresh walk. Exercise a full 16-lane block
    // followed by either a singleton or a partially occupied block.
    double theta[users * (k + 1)], scores[users * 2];
    double fitted[users * (k + 1)], fresh[users * 2];
    perdif_reuse_status reuse[users];
    OK(perdif_workspace_create_ex(&w, n, k, 8, PERDIF_KERNEL_PORTABLE, PERDIF_KERNEL_PORTABLE));
    OK(perdif_fit_batch(m, w, train, users, PERDIF_SINGLE_BEST, PERDIF_RMSE, fitted, NULL));
    OK(perdif_score_batch(m, w, test, users, fitted, fresh));
    perdif_workspace_free(w);
    OK(perdif_workspace_create_ex(&w, n, k, width, kernel, kernel));
    for (size_t count = 17; count <= users; count += 2) {
        for (int tiled = 0; tiled <= 1; ++tiled) {
            if (tiled)
                OK(perdif_fit_score_tiled(tile, w, train, test, count, PERDIF_SINGLE_BEST,
                                          PERDIF_RMSE, theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                          PERDIF_PROJECTION_AUTO, NULL, NULL, reuse));
            else
                OK(perdif_fit_score_batch(m, w, train, test, count, PERDIF_SINGLE_BEST,
                                          PERDIF_RMSE, theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                          PERDIF_PROJECTION_AUTO, NULL, NULL, reuse));
            for (size_t i = 0; i < count * (k + 1); ++i)
                assert(theta[i] == fitted[i]);
            for (size_t i = 0; i < count * 2; ++i)
                near(scores[i], fresh[i]);
            for (size_t u = 0; u < count; ++u) {
                assert(theta[u * (k + 1) + u / 4] == 1);
                assert(reuse[u] == PERDIF_REUSE_APPLIED);
                near(scores[2 * u], 0.5);
                near(scores[2 * u + 1], 0);
            }
        }
    }
    perdif_walk_tile_free(tile);
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_sparse_kernels(void) {
    const char *backend = perdif_sparse_backend();
    assert(backend && (!strcmp(backend, "portable") || !strcmp(backend, "neon") ||
                       !strcmp(backend, "avx2") || !strcmp(backend, "avx512")));
    perdif_workspace *w;
    const perdif_kernel automatic = PERDIF_KERNEL_AUTO;
    INVALID(perdif_workspace_create_ex(NULL, 3, 1, 8, automatic, automatic));
    INVALID(perdif_workspace_create_ex(&w, 3, 1, 2, automatic, automatic));
    INVALID(perdif_workspace_create_ex(&w, 3, 1, SIZE_MAX, automatic, automatic));
    INVALID(perdif_workspace_create_ex(&w, 3, 1, 8, (perdif_kernel)-1, automatic));
    INVALID(perdif_workspace_create_ex(&w, 3, 1, 8, automatic, (perdif_kernel)3));
    assert(!w);
    const size_t widths[] = {0, 1, 4, 8, 16};
    for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); ++i) {
        for (int mode = PERDIF_TRAVERSAL_PUSH; mode <= PERDIF_TRAVERSAL_AUTO; ++mode) {
            test_walk_tile(mode, widths[i], PERDIF_KERNEL_PORTABLE);
            test_walk_tile(mode, widths[i], PERDIF_KERNEL_NATIVE);
        }
    }
}

static void test_walk_tile_errors(void) {
    perdif_model *m = example_model();
    perdif_workspace *w, *wrong, *other_k, *zero, *large;
    OK(perdif_workspace_create(&w, 3, 1));
    OK(perdif_workspace_create(&wrong, 2, 1));
    OK(perdif_workspace_create(&other_k, 3, 2));
    OK(perdif_workspace_create(&zero, 3, 0));
    OK(perdif_workspace_create(&large, 3, SIZE_MAX / sizeof(double) - 1));
    perdif_walk_tile *tile;
    INVALID(perdif_walk_tile_create(NULL, m, w, ITEMS(0)));
    INVALID(perdif_walk_tile_create(&tile, NULL, w, ITEMS(0)));
    INVALID(perdif_walk_tile_create(&tile, m, NULL, ITEMS(0)));
    INVALID(perdif_walk_tile_create(&tile, m, wrong, ITEMS(0)));
    INVALID(perdif_walk_tile_create(&tile, m, zero, ITEMS(0)));
    INVALID(perdif_walk_tile_create(&tile, m, large, ITEMS(0)));
    const perdif_items bad[] = {{NULL, 0}, {NULL, 1}, ITEMS(3), ITEMS(0, 1, 0), ITEMS(0, 1, 2, 3)};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        INVALID(perdif_walk_tile_create(&tile, m, w, bad[i]));
        assert(!tile);
    }
    OK(perdif_walk_tile_create(&tile, m, w, ITEMS(0)));
    const perdif_query train = {ITEMS(0), ITEMS(1, 2)};
    const perdif_query test = {ITEMS(1, 0), ITEMS(2, 0)}, unchanged = {ITEMS(0), ITEMS(1, 0)};
    double theta[3], scores[2];
    perdif_reuse_status reuse;
    INVALID(perdif_fit_score_tiled(NULL, w, &train, &unchanged, 1, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                                   theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    // Only a qualifying row needs its validation item (here 1) in the tile.
    INVALID(perdif_fit_score_tiled(tile, w, &train, &test, 1, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                                   theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    perdif_workspace *invalid[] = {NULL, wrong, other_k};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i)
        INVALID(perdif_fit_score_tiled(tile, invalid[i], &train, &unchanged, 1,
                                       PERDIF_SINGLE_BEST, PERDIF_RMSE, theta, NULL, scores,
                                       PERDIF_SOLVER_PROJECTED, PERDIF_PROJECTION_AUTO,
                                       NULL, NULL, NULL));
    OK(perdif_fit_score_tiled(tile, w, &train, &unchanged, 1, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                              theta, NULL, scores, PERDIF_SOLVER_PROJECTED, PERDIF_PROJECTION_AUTO,
                              NULL, NULL, &reuse));
    assert(reuse == PERDIF_REUSE_HISTORY);
    near(scores[0], 1);
    near(scores[1], 0);
    perdif_walk_tile_free(tile);
    perdif_workspace_free(large);
    perdif_workspace_free(zero);
    perdif_workspace_free(other_k);
    perdif_workspace_free(wrong);
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_fit_score_errors(void) {
    perdif_model *m = example_model();
    perdif_workspace *w;
    OK(perdif_workspace_create(&w, 3, 1));
    const perdif_query train = {ITEMS(0), ITEMS(1, 2)}, test = {ITEMS(1, 0), ITEMS(2, 0)};
    const perdif_query bad[] = {
        {{NULL, 0}, ITEMS(0, 2)}, {{NULL, 2}, ITEMS(0, 2)},
        {ITEMS(0, 0), ITEMS(0, 2)}, {ITEMS(3, 0), ITEMS(0, 2)},
        {ITEMS(0, 1), {NULL, 0}}, {ITEMS(0, 1), {NULL, 2}},
        {ITEMS(0, 1), ITEMS(0, 3)}, {ITEMS(0, 1), {test.candidates.ids, SIZE_MAX}},
    };
    double theta[4], scores[4];
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i)
        INVALID(perdif_fit_score_batch(m, w, &train, bad + i, 1, PERDIF_FREE, PERDIF_RMSE,
                                       theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                       PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    const perdif_query pair[] = {train, train}, unequal[] = {test, {ITEMS(0), ITEMS(1)}};
    INVALID(perdif_fit_score_batch(m, w, pair, unequal, 2, PERDIF_FREE, PERDIF_RMSE,
                                   theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    INVALID(perdif_fit_score_batch(m, w, &train, NULL, 1, PERDIF_FREE, PERDIF_RMSE,
                                   theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    INVALID(perdif_fit_score_batch(m, w, &train, &test, 1, PERDIF_FREE, PERDIF_RMSE,
                                   theta, NULL, NULL, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    INVALID(perdif_fit_score_batch(m, w, &test, &test, 1, PERDIF_FREE, PERDIF_RMSE,
                                   theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                   PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    OK(perdif_fit_score_batch(m, w, &train, &test, 1, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                              theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                              PERDIF_PROJECTION_AUTO, NULL, NULL, NULL));
    near(scores[0], 0);
    near(scores[1], 0.25);
    // An isolated training seed selects length zero. Both the original
    // seed and the new item must then carry half of the test mass.
    const perdif_query isolated = {ITEMS(2), ITEMS(1, 0)}, added = {ITEMS(1, 2), ITEMS(0, 1, 2)};
    perdif_reuse_status reuse;
    OK(perdif_fit_score_batch(m, w, &isolated, &added, 1, PERDIF_SINGLE_BEST, PERDIF_RMSE,
                              theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                              PERDIF_PROJECTION_AUTO, NULL, NULL, &reuse));
    assert(theta[0] == 1 && reuse == PERDIF_REUSE_APPLIED);
    near(scores[0], 0);
    near(scores[1], 0.5);
    near(scores[2], 0.5);
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_batch_errors(void) {
    perdif_workspace *w;
    INVALID(perdif_workspace_create(NULL, 3, 1));
    INVALID(perdif_workspace_create(&w, 0, 1));
    INVALID(perdif_workspace_create(&w, SIZE_MAX, 1));
    INVALID(perdif_workspace_create(&w, 3, SIZE_MAX));
    assert(!w);
    perdif_workspace_free(NULL);
    perdif_model *m = example_model();
    perdif_query q[9] = {{ITEMS(0), ITEMS(1, 2)}};
    double out[9 * 2 * 2], theta[9 * 2] = {0};
    for (size_t u = 0; u < 9; ++u) {
        q[u] = q[0];
        theta[u * 2 + 1] = 1;
    }
    OK(perdif_workspace_create(&w, 2, 1));
    INVALID(perdif_walks_batch(m, w, q, 1, out));
    perdif_workspace_free(w);
    OK(perdif_workspace_create(&w, 3, 1));
    assert(strlen(perdif_projection_backend()) > 0);
    INVALID(perdif_fit_batch_ex(m, w, q, 1, PERDIF_FREE, PERDIF_RMSE,
                                out, NULL, (perdif_projection)-1, NULL));
    INVALID(perdif_fit_batch_with_solver(m, w, q, 1, PERDIF_DICTIONARY, PERDIF_RMSE,
                                         out, NULL, (perdif_solver)-1, PERDIF_PROJECTION_AUTO,
                                         NULL, NULL));
    INVALID(perdif_fit_batch_with_solver(m, w, q, 1, PERDIF_DICTIONARY, PERDIF_RMSE,
                                         out, NULL, PERDIF_SOLVER_HULL, (perdif_projection)-1,
                                         NULL, NULL));
    for (int strategy = PERDIF_FREE; strategy <= PERDIF_SINGLE_BEST; ++strategy)
        INVALID(perdif_fit_batch_with_solver(m, w, q, 1, strategy, PERDIF_RMSE, out, NULL,
                                             PERDIF_SOLVER_HULL, PERDIF_PROJECTION_AUTO,
                                             NULL, NULL));
    INVALID(perdif_walks_batch(m, w, q, 0, out));
    INVALID(perdif_walks_batch(m, w, q, SIZE_MAX, out));
    INVALID(perdif_walks_batch(m, w, NULL, 1, out));
    INVALID(perdif_score_batch(m, w, q, 1, NULL, out));
    INVALID(perdif_score_batch(m, w, q, 1, theta, NULL));
    const perdif_query oversized = {ITEMS(0), {NULL, SIZE_MAX}};
    INVALID(perdif_score_batch(m, w, &oversized, 1, theta, out));
    INVALID(perdif_walks_batch(m, w, &oversized, 1, out));
    // Malformed rows in a partial block must be rejected before dereferencing IDs.
    q[8].candidates = (perdif_items){NULL, 2};
    INVALID(perdif_walks_batch(m, w, q, 9, out));
    q[8] = q[0];
    q[8].history = (perdif_items){NULL, 1};
    INVALID(perdif_score_batch(m, w, q, 9, theta, out));
    q[8].history = ITEMS(0, 1, 2, 0);
    INVALID(perdif_walks_batch(m, w, q, 9, out));
    q[8] = q[0];
    // Reject inconsistent widths even at the start of a new block.
    q[8].candidates = ITEMS(1, 2, 2);
    INVALID(perdif_walks_batch(m, w, q, 9, out));
    INVALID(perdif_score_batch(m, w, q, 9, theta, out));
    INVALID(perdif_fit_batch(m, w, q, 9, PERDIF_FREE, PERDIF_RMSE, out, NULL));
    q[8].candidates = ITEMS(1, 1);
    INVALID(perdif_fit_batch(m, w, q, 9, PERDIF_FREE, PERDIF_RMSE, out, NULL));
    q[8].candidates = ITEMS(1, 0);
    INVALID(perdif_fit_batch(m, w, q, 9, PERDIF_FREE, PERDIF_RMSE, out, NULL));
    q[8].candidates = ITEMS(1, 3);
    INVALID(perdif_score_batch(m, w, q, 9, theta, out));
    q[8] = q[0];
    q[8].history = ITEMS(0, 0);
    INVALID(perdif_walks_batch(m, w, q, 9, out));
    theta[1] = NAN;
    INVALID(perdif_score_batch(m, w, q, 1, theta, out));
    OK(perdif_fit_batch(m, w, q, 1, PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    OK(perdif_score_batch(m, w, q, 1, theta, out));
    near(out[0], theta[1]);
    perdif_workspace_free(w);
    perdif_model_free(m);
}

static void test_recoverable_errors(void) {
    perdif_model *m = NULL;
    const uint64_t offsets[] = {0, 1, 1};
    const uint64_t columns[] = {0};
    const double values[] = {1};
    INVALID(perdif_model_create(NULL, 2, 1, offsets, columns, values));
    INVALID(perdif_model_create(&m, 0, 0, offsets, NULL, NULL));
    INVALID(perdif_model_create(&m, SIZE_MAX, 1, offsets, columns, values));
    INVALID(perdif_model_create(&m, 2, SIZE_MAX, offsets, columns, values));
    INVALID(perdif_model_create(&m, 2, 1, NULL, columns, values));
    INVALID(perdif_model_create(&m, 2, 1, offsets, NULL, values));
    INVALID(perdif_model_create(&m, 2, 1, offsets, columns, NULL));
    INVALID(perdif_model_create(&m, 2, 1, (uint64_t[]){1, 1, 1}, columns, values));
    INVALID(perdif_model_create(&m, 2, 1, (uint64_t[]){0, 0, 0}, columns, values));
    INVALID(perdif_model_create(&m, 3, 1, (uint64_t[]){0, 1, 0, 1}, columns, values));
    INVALID(perdif_model_create(&m, 2, 1, offsets, columns, (double[]){-1}));
    INVALID(perdif_model_create(&m, 2, 1, offsets, (uint64_t[]){2}, (double[]){1}));
    INVALID(perdif_model_create(&m, 2, 1, offsets, (uint64_t[]){0}, (double[]){NAN}));
    INVALID(perdif_model_create(&m, 2, 1, (uint64_t[]){0, 2, 1},
                                (uint64_t[]){0}, (double[]){1}));
    assert(perdif_model_create(&m, 1, 2, (uint64_t[]){0, 2}, (uint64_t[]){0, 0},
                               (double[]){DBL_MAX, DBL_MAX}) == PERDIF_NUMERICAL_ERROR);
    assert(!m && perdif_model_size(NULL) == 0);
    perdif_model_free(NULL);
    m = example_model();
    double theta[4] = {0, 0, 0, 0}, scores[3];
    INVALID(perdif_walks(m, ITEMS(3), ITEMS(0), 0, scores));
    INVALID(perdif_walks(m, ITEMS(0), (perdif_items){NULL, 1}, 0, scores));
    INVALID(perdif_walks(m, ITEMS(0), ITEMS(0), 0, NULL));
    INVALID(perdif_walks(m, ITEMS(1), ITEMS(3), 0, scores));
    INVALID(perdif_walks(m, ITEMS(1, 1), ITEMS(2), 0, scores));
    INVALID(perdif_walks(m, (perdif_items){0}, ITEMS(0), 0, scores));
    INVALID(perdif_walks(m, ITEMS(0), ITEMS(0), SIZE_MAX, scores));
    INVALID(perdif_score(m, ITEMS(1), 3, theta, scores));
    INVALID(perdif_score(m, ITEMS(1), 1, (double[]){-1, 2}, scores));
    INVALID(perdif_score(m, ITEMS(1), 0, NULL, scores));
    INVALID(perdif_score(m, ITEMS(1), 0, theta, NULL));
    // The Free solver's Gram matrix cannot fit, even with two candidates.
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(1, 2), INT_MAX - 1, PERDIF_FREE, PERDIF_RMSE,
                       theta, NULL));
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(0, 2), 3, PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(1, 1), 3, PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    OK(perdif_fit(m, ITEMS(0), ITEMS(1, 2), 3, PERDIF_SINGLE_BEST, PERDIF_RMSE, theta, NULL));
    OK(perdif_score(m, ITEMS(0), 3, theta, scores));
    near(scores[1], 1);
    perdif_model_free(m);
    perdif_metrics metrics;
    INVALID(perdif_evaluate(NULL, 1, 1, &metrics));
    INVALID(perdif_evaluate(scores, 0, 1, &metrics));
    INVALID(perdif_evaluate(scores, 3, 0, &metrics));
    INVALID(perdif_evaluate(scores, 3, 1, NULL));
    INVALID(perdif_evaluate((double[]){NAN, 0}, 2, 1, &metrics));
    INVALID(perdif_evaluate((double[]){1, INFINITY}, 2, 1, &metrics));
    for (int s = PERDIF_OK; s <= PERDIF_NUMERICAL_ERROR; ++s)
        assert(strlen(perdif_strerror(s)) > 0);
}

int main(void) {
    test_graph();
    test_joint_walk();
    test_fit();
    test_batch_scoring(0);
    test_batch_scoring(1);
    test_batch_scoring(31);
    test_batch_fit();
    test_traversal();
    test_edge_ids(UINT16_MAX);
    test_edge_ids(UINT16_MAX + 1u);
    test_hull_fit(1);
    test_hull_fit(31);
    test_fit_score(0);
    test_fit_score(1);
    test_sparse_kernels();
    test_walk_tile_errors();
    test_shared_seed();
    test_fit_score_errors();
    test_batch_errors();
    test_recoverable_errors();
    puts("PerDif public API tests passed.");
    return 0;
}
