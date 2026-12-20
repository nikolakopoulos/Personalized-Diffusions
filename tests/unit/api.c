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
    INVALID(perdif_model_bipartite(&joint, m, 2, users, NAN));
    INVALID(perdif_model_bipartite(&joint, m, 1, (perdif_items[]){ITEMS(1, 1)}, 0.2));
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

static void test_fit(void) {
    perdif_model *m = example_model();
    double theta[4], mu[3];
    for (int strategy = PERDIF_FREE; strategy <= PERDIF_DICTIONARY; ++strategy) {
        for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
            OK(perdif_fit(m, ITEMS(0), ITEMS(1, 2), 3, strategy, loss, theta, mu));
            double tail = 1;
            for (size_t step = 0; step < 3; ++step) {
                double continuation = mu[2 - step];
                assert(continuation >= 0 && continuation <= 1);
                near(theta[step], tail * (1 - continuation));
                tail *= continuation;
            }
            near(theta[3], tail);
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

static void test_recoverable_errors(void) {
    perdif_model *m = NULL;
    const uint64_t offsets[] = {0, 1, 1};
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
    INVALID(perdif_walks(m, ITEMS(1), ITEMS(3), 0, scores));
    INVALID(perdif_walks(m, ITEMS(1, 1), ITEMS(2), 0, scores));
    INVALID(perdif_walks(m, (perdif_items){0}, ITEMS(0), 0, scores));
    INVALID(perdif_walks(m, ITEMS(0), ITEMS(0), SIZE_MAX, scores));
    INVALID(perdif_score(m, ITEMS(1), 3, theta, scores));
    // The Free solver's Gram matrix cannot fit, even with two candidates.
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(1, 2), INT_MAX - 1, PERDIF_FREE, PERDIF_RMSE,
                       theta, NULL));
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(0, 2), 3, PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    INVALID(perdif_fit(m, ITEMS(0), ITEMS(1, 1), 3, PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    OK(perdif_fit(m, ITEMS(0), ITEMS(1, 2), 3, PERDIF_SINGLE_BEST, PERDIF_RMSE, theta, NULL));
    OK(perdif_score(m, ITEMS(0), 3, theta, scores));
    near(scores[1], 1);
    perdif_model_free(m);
    assert(strlen(perdif_strerror(PERDIF_INVALID_ARGUMENT)) > 0);
}

int main(void) {
    test_graph();
    test_joint_walk();
    test_fit();
    test_recoverable_errors();
    puts("PerDif public API tests passed.");
    return 0;
}
