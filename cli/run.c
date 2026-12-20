/*
 PerDif command orchestration. File handling and parallelism live entirely
 outside the public per-user numerical API.

 Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
*/
#include <pthread.h>
#include <stdarg.h>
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

// Accumulate validation metrics in fixed blocks of users. Their boundaries
// and summation order do not change when the number of workers changes.
typedef struct {
    const options_t *options;
    const dataset_t *data;
    result_t *results;
    size_t blocks, workers, id;
} worker_t;

static void validate_user(const worker_t *w, size_t m, size_t u, size_t block, double *walks) {
    size_t k = w->options->k;
    const item_model_t *model = &w->data->models[m];
    const split_t *train = &w->data->train;
    perdif_items candidates = {train->candidates[u], train->count};
    check(perdif_walks(model->model, history(train, u), candidates, k, walks), model, u);
    result_t *result = &w->results[m];
    for (size_t step = 1; step <= k; ++step) {
        const double *scores = walks + step * train->count;
        perdif_metrics metrics;
        check(perdif_evaluate(scores, train->count, TOP_N, &metrics), model, u);
        add_metrics(&result->metrics[block * (k + 1) + step], metrics);
        if (result->scores && step == VALIDATION_STEP)
            memcpy(result->scores + u * train->count, scores, train->count * sizeof(double));
    }
}

static void fit_user(const worker_t *w, size_t m, size_t u, double *all_scores, double *scores) {
    const options_t *o = w->options;
    const item_model_t *model = &w->data->models[m];
    const split_t *train = &w->data->train, *test = &w->data->test;
    result_t *result = &w->results[m];
    double *theta = result->theta + u * (o->k + 1);
    double *mu = result->mu + u * o->k;
    perdif_items candidates = {train->candidates[u], train->count};
    check(perdif_fit(model->model, history(train, u), candidates, o->k, o->strategy, o->loss, theta,
                     mu),
          model, u);

    // Reintroduce the validation target when scoring the test candidates.
    check(perdif_score(model->model, history(test, u), o->k, theta, all_scores), model, u);
    for (size_t j = 0; j < test->count; ++j)
        scores[j] = all_scores[test->candidates[u][j]];
    check(perdif_evaluate(scores, test->count, TOP_N, &result->metrics[u]), model, u);
    if (result->scores)
        memcpy(result->scores + u * test->count, scores, test->count * sizeof(double));
}

static void *run_worker(void *arg) {
    const worker_t *w = arg;
    const dataset_t *data = w->data;
    bool select = w->options->selection;
    size_t capacity = select ? product(w->options->k + 1, data->train.count) : data->n_items;
    double *workspace = allocate(capacity, sizeof(double));
    double *scores = select ? NULL : allocate(data->test.count, sizeof(double));
    size_t tasks = product(w->blocks, data->n_models);
    for (size_t task = w->id; task < tasks; task += w->workers) {
        // -num_threads distributes workers across models first.
        size_t m = w->options->total_threads ? task % data->n_models : task / w->blocks;
        size_t b = w->options->total_threads ? task / data->n_models : task % w->blocks;
        size_t from = b * data->n_users / w->blocks;
        size_t end = (b + 1) * data->n_users / w->blocks;
        for (size_t u = from; u < end; ++u) {
            if (select)
                validate_user(w, m, u, b, workspace);
            else
                fit_user(w, m, u, workspace, scores);
        }
    }
    free(scores);
    free(workspace);
    return NULL;
}

static void execute(worker_t plan) {
    worker_t *args = allocate(plan.workers, sizeof(*args));
    pthread_t *threads = allocate(plan.workers, sizeof(*threads));
    for (size_t i = 0; i < plan.workers; ++i) {
        args[i] = plan;
        args[i].id = i;
        int err = pthread_create(&threads[i], NULL, run_worker, &args[i]);
        if (err)
            fail("pthread_create: %s", strerror(err));
    }
    for (size_t i = 0; i < plan.workers; ++i) {
        int err = pthread_join(threads[i], NULL);
        if (err)
            fail("pthread_join: %s", strerror(err));
    }
    free(threads);
    free(args);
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
    dataset_t data = load_dataset(&args);
    size_t blocks = data.n_users < 1024 ? data.n_users : 1024;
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
        }
        if (args.save_scores) {
            size_t count = selection ? data.train.count : data.test.count;
            out[m].scores = allocate(product(data.n_users, count), sizeof(double));
        }
    }

    worker_t plan = {&args, &data, out, blocks, workers, 0};
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    execute(plan);
    if (selection)
        reduce_validation(plan);
    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = end.tv_sec - start.tv_sec + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("%s with %zu worker(s) in %.3f sec\n",
           selection ? "Validated models" : "Fitted and evaluated", workers, elapsed);
    write_results(&args, &data, out, workers);
    for (size_t i = 0; i < data.n_models; ++i) {
        free(out[i].theta);
        free(out[i].mu);
        free(out[i].scores);
        free(out[i].metrics);
    }
    free(out);
    free_dataset(&data);
    free(args.input_dir);
    free(args.output_dir);
    free(args.legacy_test);
    return EXIT_SUCCESS;
}
