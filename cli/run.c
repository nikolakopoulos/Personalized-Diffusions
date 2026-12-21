/*
 PerDif command orchestration. File handling and parallelism live entirely
 outside the public per-user numerical API.

 Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
*/
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cli.h"

_Noreturn void fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
    fputc('\n', stderr);
    exit(EXIT_FAILURE);
}

double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        fail("Cannot read monotonic clock");
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

size_t product(size_t rows, size_t columns) {
    if (columns && rows > SIZE_MAX / columns)
        fail("Array dimensions exceed addressable memory");
    return rows * columns;
}

void *allocate(size_t count, size_t size) {
    size_t bytes = product(count, size);
    void *p = calloc(1, bytes);
    if (!p)
        fail("Cannot allocate %zu bytes", bytes);
    return p;
}

char *join_path(const char *dir, const char *name, const char *suffix) {
    size_t size = strlen(dir) + strlen(name) + strlen(suffix) + 2;
    char *path = allocate(size, 1);
    snprintf(path, size, "%s/%s%s", dir, name, suffix);
    return path;
}

static perdif_items history(const split_t *split, size_t u) {
    size_t start = split->offsets[u];
    return (perdif_items){split->items + start, split->offsets[u + 1] - start};
}

static void check(perdif_status status, const item_model_t *model, size_t user) {
    if (status != PERDIF_OK)
        fail("%s: user %zu: %s", model->name, user + 1, perdif_strerror(status));
}

static void add_metrics(perdif_metrics *sum, perdif_metrics m) {
    sum->hr += m.hr;
    sum->arhr += m.arhr;
    sum->ndcg += m.ndcg;
}

typedef struct {
    double fit, score, evaluate;
} timings_t;

// Accumulate validation metrics in fixed blocks of users. Their boundaries
// and summation order do not change when the number of workers changes.
typedef struct {
    const options_t *options;
    const dataset_t *data;
    result_t *results;
    size_t blocks, workers;
    atomic_size_t *next;
    timings_t times;
} worker_t;

// Query order and block boundaries are identical for both kernel choices.
enum { CHUNK = 8 };

static void queries(perdif_query *q, const split_t *split, size_t from, size_t count) {
    for (size_t j = 0; j < count; ++j) {
        q[j].history = history(split, from + j);
        q[j].candidates = (perdif_items){split->candidates[from + j], split->count};
    }
}

static void validate(worker_t *w, size_t m, size_t from, size_t count, size_t block,
                     perdif_workspace *workspace, double *walks) {
    size_t k = w->options->k;
    const item_model_t *model = &w->data->models[m];
    const split_t *train = &w->data->train;
    perdif_query q[CHUNK];
    double start = w->options->profile ? seconds() : 0;
    queries(q, train, from, count);
    if (workspace)
        check(perdif_walks_batch(model->model, workspace, q, count, walks), model, from);
    else
        check(perdif_walks(model->model, q->history, q->candidates, k, walks), model, from);

    if (w->options->profile) {
        double end = seconds();
        w->times.score += end - start;
        start = end;
    }
    result_t *result = &w->results[m];
    for (size_t j = 0; j < count; ++j) {
        for (size_t step = 1; step <= k; ++step) {
            const double *scores = walks + (j * (k + 1) + step) * train->count;
            perdif_metrics metrics;
            check(perdif_evaluate(scores, train->count, TOP_N, &metrics), model, from + j);
            add_metrics(&result->metrics[block * (k + 1) + step], metrics);
            if (result->scores && step == VALIDATION_STEP)
                memcpy(result->scores + (from + j) * train->count, scores,
                       train->count * sizeof(double));
        }
    }
    if (w->options->profile)
        w->times.evaluate += seconds() - start;
}

static void learn(worker_t *w, size_t m, size_t from, size_t count,
                  perdif_workspace *workspace, double *scores, double *catalog) {
    const options_t *o = w->options;
    const item_model_t *model = &w->data->models[m];
    const split_t *train = &w->data->train, *test = &w->data->test;
    result_t *result = &w->results[m];
    double *theta = result->theta + from * (o->k + 1);
    double *mu = result->mu + from * o->k;
    perdif_query q[CHUNK];
    double start = w->options->profile ? seconds() : 0;
    queries(q, train, from, count);

    // Fit on R, then start a fresh walk on R_full, including validation.
    if (workspace) {
        perdif_diagnostics *diag = result->diagnostics ? result->diagnostics + from : NULL;
        perdif_solver_info *info = result->solver_info ? result->solver_info + from : NULL;
        check(perdif_fit_batch_with_solver(model->model, workspace, q, count, o->strategy,
                                           o->loss, theta, mu, o->solver, o->projection, diag, info),
              model, from);
    } else {
        check(perdif_fit(model->model, q->history, q->candidates, o->k, o->strategy,
                         o->loss, theta, mu), model, from);
    }
    if (o->profile) {
        double end = seconds();
        w->times.fit += end - start;
        start = end;
    }
    if (workspace) {
        queries(q, test, from, count);
        check(perdif_score_batch(model->model, workspace, q, count, theta, scores), model, from);
    } else {
        check(perdif_score(model->model, history(test, from), o->k, theta, catalog), model, from);
        for (size_t i = 0; i < test->count; ++i)
            scores[i] = catalog[test->candidates[from][i]];
    }
    if (o->profile) {
        double end = seconds();
        w->times.score += end - start;
        start = end;
    }
    for (size_t j = 0; j < count; ++j)
        check(perdif_evaluate(scores + j * test->count, test->count, TOP_N,
                              &result->metrics[from + j]), model, from + j);
    if (result->scores)
        memcpy(result->scores + from * test->count, scores, count * test->count * sizeof(double));
    if (o->profile)
        w->times.evaluate += seconds() - start;
}

static void *run_worker(void *arg) {
    // Keep counters local through the hot loop. Publish once before join.
    worker_t local = *(worker_t *)arg;
    worker_t *w = &local;
    const dataset_t *data = w->data;
    const options_t *o = w->options;
    size_t chunk = o->reference ? 1 : CHUNK;
    size_t row = o->selection ? product(o->k + 1, data->train.count) : data->test.count;
    double *scores = allocate(product(chunk, row), sizeof(double));
    double *catalog = o->reference && !o->selection ? allocate(data->n_items, sizeof(double)) : NULL;
    perdif_workspace *workspace = NULL;
    if (!o->reference) {
        perdif_status status = perdif_workspace_create(&workspace, data->n_items, o->k);
        if (status != PERDIF_OK)
            fail("Cannot create worker workspace: %s", perdif_strerror(status));
    }
    size_t tasks = product(w->blocks, data->n_models);
    size_t chunks = 1 + (data->n_users - 1) / CHUNK;
    for (;;) {
        size_t task = atomic_fetch_add_explicit(w->next, 1, memory_order_relaxed);
        if (task >= tasks)
            break;
        // -num_threads distributes workers across models first.
        size_t m = o->total_threads ? task % data->n_models : task / w->blocks;
        size_t b = o->total_threads ? task / data->n_models : task % w->blocks;
        size_t from = (b * chunks / w->blocks) * CHUNK;
        size_t end = ((b + 1) * chunks / w->blocks) * CHUNK;
        if (end > data->n_users)
            end = data->n_users;
        for (size_t u = from; u < end; u += chunk) {
            size_t n = end - u < chunk ? end - u : chunk;
            if (o->selection)
                validate(w, m, u, n, b, workspace, scores);
            else
                learn(w, m, u, n, workspace, scores, catalog);
        }
    }
    perdif_workspace_free(workspace);
    free(catalog);
    free(scores);
    ((worker_t *)arg)->times = w->times;
    return NULL;
}

static timings_t execute(worker_t plan) {
    atomic_size_t next;
    atomic_init(&next, 0);
    plan.next = &next;
    timings_t total = {0};
    worker_t *workers = allocate(plan.workers, sizeof(*workers));
    pthread_t *threads = allocate(plan.workers, sizeof(*threads));
    for (size_t i = 0; i < plan.workers; ++i) {
        workers[i] = plan;
        int err = pthread_create(&threads[i], NULL, run_worker, &workers[i]);
        if (err)
            fail("pthread_create: %s", strerror(err));
    }
    for (size_t i = 0; i < plan.workers; ++i) {
        int err = pthread_join(threads[i], NULL);
        if (err)
            fail("pthread_join: %s", strerror(err));
        total.fit += workers[i].times.fit;
        total.score += workers[i].times.score;
        total.evaluate += workers[i].times.evaluate;
    }
    free(workers);
    free(threads);
    return total;
}

static void reduce_validation(worker_t plan) {
    size_t width = plan.options->k + 1;
    for (size_t m = 0; m < plan.data->n_models; ++m) {
        perdif_metrics *values = plan.results[m].metrics;
        for (size_t k = 1; k < width; ++k) {
            for (size_t b = 1; b < plan.blocks; ++b)
                add_metrics(&values[k], values[b * width + k]);
            values[k].hr /= plan.data->n_users;
            values[k].arhr /= plan.data->n_users;
            values[k].ndcg /= plan.data->n_users;
        }
    }
}

int run_command(int argc, char **argv, bool selection) {
    options_t args = parse_options(argc, argv, selection);
    double start = seconds();
    dataset_t data = load_dataset(&args);
    printf("Input time: %.6f sec\n", seconds() - start);
    size_t chunks = 1 + (data.n_users - 1) / CHUNK;
    size_t blocks = chunks < 1024 ? chunks : 1024;
    size_t limit = args.total_threads ? product(blocks, data.n_models) : blocks;
    size_t workers = args.total_threads ? args.total_threads : args.user_threads;
    if (workers > limit)
        workers = limit;

    result_t *out = allocate(data.n_models, sizeof(*out));
    for (size_t m = 0; m < data.n_models; ++m) {
        if (selection) {
            out[m].metrics = allocate(product(blocks, args.k + 1), sizeof(perdif_metrics));
        } else {
            out[m].metrics = allocate(data.n_users, sizeof(perdif_metrics));
            out[m].theta = allocate(product(data.n_users, args.k + 1), sizeof(double));
            out[m].mu = allocate(product(data.n_users, args.k), sizeof(double));
            if (args.diagnostics) {
                out[m].diagnostics = allocate(data.n_users, sizeof(perdif_diagnostics));
                if (args.solver == PERDIF_SOLVER_HULL)
                    out[m].solver_info = allocate(data.n_users, sizeof(perdif_solver_info));
            }
        }
        if (args.save_scores) {
            size_t count = selection ? data.train.count : data.test.count;
            out[m].scores = allocate(product(data.n_users, count), sizeof(double));
        }
    }

    worker_t plan = {.options = &args, .data = &data, .results = out,
                     .blocks = blocks, .workers = workers};
    start = seconds();
    timings_t times = execute(plan);
    if (selection)
        reduce_validation(plan);
    double elapsed = seconds() - start;
    printf("%s with %zu worker(s) in %.6f sec\n",
           selection ? "Validated models" : "Fitted and evaluated", workers, elapsed);
    if (args.profile)
        printf("Profile model=%.9f history=%.9f candidates=%.9f fit=%.9f score=%.9f evaluate=%.9f "
               "source=%.9f payload=%.9f validation=%.9f split_workers=%zu checksum_workers=%zu\n",
               data.model_seconds, data.history_seconds, data.candidate_seconds, times.fit,
               times.score, times.evaluate, data.candidate_profile.source,
               data.candidate_profile.payload, data.candidate_profile.validation,
               data.split_workers, data.candidate_profile.checksum_workers);
    write_results(&args, &data, out, workers);
    for (size_t i = 0; i < data.n_models; ++i) {
        free(out[i].theta);
        free(out[i].mu);
        free(out[i].scores);
        free(out[i].metrics);
        free(out[i].diagnostics);
        free(out[i].solver_info);
    }
    free(out);
    free_dataset(&data);
    free(args.input_dir);
    free(args.output_dir);
    free(args.legacy_test);
    return EXIT_SUCCESS;
}
