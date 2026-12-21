/* Deterministic, single-caller benchmark using only the public PerDif API. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <perdif/perdif.h>

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HISTORY = 4, MAX_CANDIDATES = 100, ROUNDS = 5 };

typedef struct {
    const char *name;
    perdif_traversal traversal;
    perdif_model *model;
    double build, times[ROUNDS], max_error;
} trial;

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void check(perdif_status status) {
    if (status != PERDIF_OK)
        fail(perdif_strerror(status));
}

static void *array(size_t rows, size_t cols, size_t width) {
    if (rows > SIZE_MAX / width / cols)
        fail("Array too large");
    void *p = calloc(rows * cols, width);
    if (!p)
        fail("Out of memory");
    return p;
}

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        fail("Cannot read the monotonic clock");
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// Each row has one edge to its successor and one to a sampled destination
// in each remaining disjoint band. The offsets are unique and nonzero.
static void make_graph(size_t n, size_t degree, trial *trials, size_t methods) {
    uint64_t *columns = array(n, degree, sizeof(*columns));
    uint64_t *offsets = array(n + 1, 1, sizeof(*offsets));
    double *weights = array(n, degree, sizeof(*weights));
    size_t band = (n - 1) / degree;
    uint32_t state = 2019;
    for (size_t i = 0; i < n; ++i) {
        offsets[i] = i * degree;
        for (size_t j = 0; j < degree; ++j) {
            state = 1664525u * state + 1013904223u;
            size_t offset = 1 + j * band + (j ? state % band : 0);
            columns[i * degree + j] = (i + offset) % n;
            weights[i * degree + j] = 1 + (state >> 16) % 97;
        }
    }
    offsets[n] = n * degree;
    for (size_t i = 0; i < methods; ++i) {
        trial *t = &trials[i];
        double start = now();
        if (methods == 1)
            check(perdif_model_create(&t->model, n, n * degree, offsets, columns, weights));
        else
            check(perdif_model_create_ex(&t->model, n, n * degree, offsets, columns, weights,
                                         t->traversal));
        t->build = now() - start;
    }
    free(weights);
    free(columns);
    free(offsets);
}

static int compare_times(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark_traversal(trial *trials, size_t methods, const perdif_query *queries,
                                size_t users, size_t k) {
    size_t count = queries[0].candidates.count;
    if (k + 1 > SIZE_MAX / count)
        fail("Array too large");
    size_t stride = (k + 1) * count;
    double *reference = array(users, stride, sizeof(*reference));
    double *walks = array(users, stride, sizeof(*walks));
    perdif_workspace *w;
    check(perdif_workspace_create(&w, perdif_model_size(trials[0].model), k));

    // Warm every method once, preserving the push results for every check.
    // Rotate the first method in successive rounds. Check outside the timer.
    for (size_t round = 0; round <= ROUNDS; ++round) {
        for (size_t i = 0; i < methods; ++i) {
            trial *t = &trials[(round + i) % methods];
            double start = now();
            check(perdif_walks_batch(t->model, w, queries, users, walks));
            double elapsed = now() - start;
            if (round)
                t->times[round - 1] = elapsed;
            else if (!i)
                memcpy(reference, walks, users * stride * sizeof(*walks));
            for (size_t j = 0; j < users * stride; ++j) {
                double error = fabs(walks[j] - reference[j]);
                if (!isfinite(error) || error > 1e-12)
                    fail("Traversal disagrees with push");
                t->max_error = fmax(t->max_error, error);
            }
        }
    }
    for (size_t i = 0; i < methods; ++i) {
        trial *t = &trials[i];
        qsort(t->times, ROUNDS, sizeof(*t->times), compare_times);
        printf("traversal=%s build_s=%.9g median_walk_s=%.9g max_abs_error=%.3g\n",
               t->name, t->build, t->times[ROUNDS / 2], t->max_error);
    }
    perdif_workspace_free(w);
    free(walks);
    free(reference);
}

static void verify(const perdif_model *model, perdif_query q, size_t k,
                   const double *theta, const double *scores) {
    double total = 0;
    for (size_t i = 0; i < perdif_model_size(model); ++i) {
        if (!isfinite(scores[i]) || scores[i] < 0)
            fail("Invalid item score");
        total += scores[i];
    }
    if (fabs(total - 1.0) > 1e-9)
        fail("Item probabilities do not sum to one");

    // Compare streaming scores with an explicit sum of the K+1 walks.
    size_t count = q.candidates.count;
    double *walks = array(k + 1, count, sizeof(*walks));
    check(perdif_walks(model, q.history, q.candidates, k, walks));
    double max_error = 0;
    for (size_t c = 0; c < count; ++c) {
        double score = 0;
        for (size_t t = 0; t <= k; ++t)
            score += theta[t] * walks[t * count + c];
        double error = fabs(score - scores[q.candidates.ids[c]]);
        if (!isfinite(error) || error > 1e-12)
            fail("Score disagrees with the explicit walk mixture");
        max_error = fmax(max_error, error);
    }
    free(walks);
    printf("score_mass=%.12g max_abs_error=%.3g\n", total, max_error);
}

int main(int argc, char **argv) {
    const char *usage = "Usage: perdif_benchmark [--traversal] [items [degree [users [K]]]]";
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        puts(usage);
        return 0;
    }
    int traversal = argc > 1 && !strcmp(argv[1], "--traversal");
    if (traversal) {
        ++argv;
        --argc;
    }
    if (argc > 5)
        fail(usage);
    size_t args[] = {4096, 16, 256, 5};
    for (int i = 1; i < argc; ++i) {
        char *end;
        errno = 0;
        long x = strtol(argv[i], &end, 10);
        if (errno || *end || x < 1 || x >= INT_MAX)
            fail(usage);
        args[i - 1] = (size_t)x;
    }
    size_t n = args[0], degree = args[1], users = args[2], k = args[3];
    if (n < HISTORY + 2 || degree >= n)
        fail("Use at least six items and degree < items");

    trial trials[] = {
        {.name = "push", .traversal = PERDIF_TRAVERSAL_PUSH},
        {.name = "pull", .traversal = PERDIF_TRAVERSAL_PULL},
        {.name = "auto", .traversal = PERDIF_TRAVERSAL_AUTO},
    };
    size_t methods = traversal ? sizeof(trials) / sizeof(trials[0]) : 1;
    make_graph(n, degree, trials, methods);
    size_t count = n - HISTORY < MAX_CANDIDATES ? n - HISTORY : MAX_CANDIDATES;
    printf("items=%zu degree=%zu edges=%zu density=%.8g", n, degree, n * degree, (double)degree / n);
    if (!traversal)
        printf(" build_s=%.9g", trials[0].build);
    printf("\nusers=%zu K=%zu history=%d candidates=%zu", users, k, HISTORY, count);

    // A cyclic list supplies four observed items followed by unseen candidates.
    uint64_t *ids = array(n + HISTORY + count, 1, sizeof(*ids));
    for (size_t i = 0; i < n + HISTORY + count; ++i)
        ids[i] = i % n;
    perdif_query *queries = array(users, 1, sizeof(*queries));
    for (size_t u = 0; u < users; ++u) {
        size_t start = (UINT64_C(2654435761) * u) % n;
        queries[u].history = (perdif_items){ids + start, HISTORY};
        queries[u].candidates = (perdif_items){ids + start + HISTORY, count};
    }
    if (traversal) {
        printf(" rounds=%d\n", ROUNDS);
        benchmark_traversal(trials, methods, queries, users, k);
        for (size_t i = 0; i < methods; ++i)
            perdif_model_free(trials[i].model);
        free(queries);
        free(ids);
        return 0;
    }

    puts(" strategy=free loss=rmse");
    perdif_model *model = trials[0].model;
    double *theta = array(users, k + 1, sizeof(*theta));
    double *scores = array(n, 1, sizeof(*scores));

    // Warm up both public calls before timing the full workload.
    check(perdif_fit(model, queries[0].history, queries[0].candidates, k,
                     PERDIF_FREE, PERDIF_RMSE, theta, NULL));
    check(perdif_score(model, queries[0].history, k, theta, scores));

    // Repeat small workloads so the timer can resolve even one-user runs.
    const double minimum_seconds = 0.02;
    double start = now(), fit, score, checksum;
    size_t fit_passes = 0, score_passes = 0;
    do {
        for (size_t u = 0; u < users; ++u)
            check(perdif_fit(model, queries[u].history, queries[u].candidates, k,
                             PERDIF_FREE, PERDIF_RMSE, theta + u * (k + 1), NULL));
        ++fit_passes;
        fit = now() - start;
    } while (fit < minimum_seconds);

    start = now();
    do {
        checksum = 0;
        for (size_t u = 0; u < users; ++u) {
            check(perdif_score(model, queries[u].history, k, theta + u * (k + 1), scores));
            checksum += scores[queries[u].candidates.ids[0]];
        }
        ++score_passes;
        score = now() - start;
    } while (score < minimum_seconds);
    if (!isfinite(checksum))
        fail("Invalid checksum");
    printf("fit_s=%.9g fit_passes=%zu fit_users_per_s=%.6g\n",
           fit, fit_passes, users * (double)fit_passes / fit);
    printf("score_s=%.9g score_passes=%zu score_users_per_s=%.6g checksum=%.12g\n",
           score, score_passes, users * (double)score_passes / score, checksum);
    verify(model, queries[users - 1], k, theta + (users - 1) * (k + 1), scores);

    free(scores);
    free(theta);
    free(queries);
    free(ids);
    perdif_model_free(model);
    return 0;
}
