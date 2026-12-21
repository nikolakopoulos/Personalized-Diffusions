/*
 Store PerDif experiments. Keep the original names and numeric precision
 for compatibility with existing evaluation scripts.

 Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
*/
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cli.h"

typedef struct {
    char *path;
    FILE *file;
} output_t;

void ensure_directory(const char *path) {
    char *copy = strdup(path);
    if (!copy)
        fail("Cannot allocate directory path");
    for (char *p = copy + 1;; ++p) {
        if (*p != '/' && *p != '\0')
            continue;
        char saved = *p;
        *p = '\0';
        if (mkdir(copy, 0777) && errno != EEXIST)
            fail("%s: %s", copy, strerror(errno));
        if (!saved)
            break;
        *p = saved;
    }
    free(copy);
}

static output_t open_output(const char *dir, const char *name, const char *suffix) {
    char *path = join_path(dir, name, suffix);
    FILE *file = fopen(path, "w");
    if (!file)
        fail("%s: %s", path, strerror(errno));
    return (output_t){path, file};
}

static void close_output(output_t out) {
    if (ferror(out.file) || fclose(out.file))
        fail("%s: %s", out.path, strerror(errno));
    free(out.path);
}

static void write_matrix(output_t out, const double *values, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j)
            fprintf(out.file, "%.10f ", values[i * cols + j]);
        fputc('\n', out.file);
    }
    close_output(out);
}

static const char *reason_name(perdif_stop_reason reason) {
    switch (reason) {
    case PERDIF_STOP_TOLERANCE:
        return "tolerance";
    case PERDIF_STOP_LIMIT:
        return "limit";
    case PERDIF_STOP_ZERO_CURVATURE:
        return "zero-curvature";
    case PERDIF_STOP_SINGLE_BEST:
        return "single-best";
    case PERDIF_STOP_GAP:
        return "gap";
    }
    fail("Unknown fitting stop reason: %d", (int)reason);
}

static void write_diagnostics(output_t out, const perdif_diagnostics *rows,
                              const perdif_solver_info *info, size_t users) {
    fputs("user\titerations\tprojections_reused\treason\tmax_change\tobjective\tdual_gap\t"
          "feasibility", out.file);
    if (info)
        fputs("\tsolver\ttransfers", out.file);
    fputc('\n', out.file);
    for (size_t i = 0; i < users; ++i) {
        const perdif_diagnostics *d = &rows[i];
        fprintf(out.file, "%zu\t%zu\t%zu\t%s\t%.17g\t%.17g\t%.17g\t%.17g", i,
                d->iterations, d->projections_reused, reason_name(d->reason), d->max_change,
                d->objective, d->dual_gap, d->feasibility);
        if (info)
            fprintf(out.file, "\t%s\t%zu",
                    info[i].used == PERDIF_SOLVER_HULL ? "hull" : "projected", info[i].transfers);
        fputc('\n', out.file);
    }
    close_output(out);
}

static void write_test(const char *dir, const char *name, size_t users,
                       const perdif_metrics *metrics) {
    output_t out = open_output(dir, name, ".results");
    fprintf(out.file, "#user\tHR\tARHR\tNDCG\n\n");
    perdif_metrics mean = {0};
    for (size_t i = 0; i < users; ++i) {
        perdif_metrics m = metrics[i];
        fprintf(out.file, "%zu\t%.4f\t%.4f\t%.4f\n", i, m.hr, m.arhr, m.ndcg);
        mean.hr += m.hr;
        mean.arhr += m.arhr;
        mean.ndcg += m.ndcg;
    }
    mean.hr /= users;
    mean.arhr /= users;
    mean.ndcg /= users;
    fprintf(out.file, "\nMEAN:\t%.4f\t%.4f\t%.4f\n", mean.hr, mean.arhr, mean.ndcg);
    close_output(out);
    printf("RESULTS : %s: HR=%.4f  ARHR=%.4f  NDCG=%.4f\n", name, mean.hr, mean.arhr, mean.ndcg);
}

typedef struct {
    const char *model;
    size_t step;
    double value;
} best_t;

static void consider(best_t *best, const char *model, size_t step, double value) {
    // On ties keep the first model in filename order and shortest step.
    if (!best->model || value > best->value)
        *best = (best_t){model, step, value};
}

static void write_validation(const char *dir, const dataset_t *data, const result_t *results,
                             size_t k) {
    best_t hr = {0}, arhr = {0}, ndcg = {0};
    for (size_t m = 0; m < data->n_models; ++m) {
        const char *name = data->models[m].name;
        output_t out = open_output(dir, name, ".trend");
        fprintf(out.file, "#HR\tARHR\tNDCG\n0.0000\t0.0000\t0.0000\n");
        for (size_t step = 1; step <= k; ++step) {
            perdif_metrics x = results[m].metrics[step];
            fprintf(out.file, "%.4f\t%.4f\t%.4f\n", x.hr, x.arhr, x.ndcg);
            consider(&hr, name, step, x.hr);
            consider(&arhr, name, step, x.arhr);
            consider(&ndcg, name, step, x.ndcg);
        }
        close_output(out);
    }
    printf("The best models in CV are    : HR:%s ARHR:%s NDCG:%s\n", hr.model, arhr.model,
           ndcg.model);
    printf("The best scores in CV are    : HR:%f ARHR:%f NDCG:%f\n", hr.value, arhr.value,
           ndcg.value);
    printf("The best walk_steps in CV are: HR:%zu ARHR:%zu NDCG:%zu\n", hr.step, arhr.step,
           ndcg.step);
}

// Escape separators in arbitrary paths so metadata remains two-column TSV.
static void write_text(FILE *file, const char *key, const char *value) {
    fprintf(file, "%s\t", key);
    for (const char *p = value; *p; ++p) {
        switch (*p) {
        case '\\':
            fputs("\\\\", file);
            break;
        case '\t':
            fputs("\\t", file);
            break;
        case '\r':
            fputs("\\r", file);
            break;
        case '\n':
            fputs("\\n", file);
            break;
        default:
            fputc(*p, file);
        }
    }
    fputc('\n', file);
}

static void write_metadata(const options_t *o, const dataset_t *data, size_t workers) {
    const char *command = o->selection ? "mselect" : "learn";
    output_t out = open_output(o->output_dir, command, ".tsv");
    FILE *f = out.file;
    fprintf(f, "key\tvalue\ncommand\tperdif_%s\n", command);
    write_text(f, "input_dir", o->input_dir);
    fprintf(f, "users\t%zu\nitems\t%zu\nvalidation_candidates\t%zu\n", data->n_users, data->n_items,
            data->train.count);
    fprintf(f, "max_walk\t%zu\ntop_n\t%d\nworkers\t%zu\nsave_vals\t%d\n", o->k, TOP_N, workers,
            o->save_scores);
    write_text(f, "kernels", o->reference ? "reference" : "batch");
    if (o->input_threads)
        fprintf(f, "input_threads\t%zu\n", o->input_threads);
    if (o->cache_dir)
        write_text(f, "cache_dir", o->cache_dir);
    if (o->cache_inputs)
        write_text(f, "cache_inputs", "1");
    if (o->width_name)
        write_text(f, "batch_width", o->width_name);
    if (o->push_name)
        write_text(f, "push_kernel", o->push_name);
    if (o->pull_name)
        write_text(f, "pull_kernel", o->pull_name);
    if (o->width_name || o->push_name || o->pull_name)
        write_text(f, "sparse_backend", perdif_sparse_backend());
    if (o->traversal_name)
        write_text(f, "traversal", o->traversal_name);
    if (!o->selection) {
        write_text(f, "test_file", data->test_path);
        fprintf(f, "test_candidates\t%zu\nstrategy\t%s\nloss\t%s\n", data->test.count,
                o->strategy_name, o->loss == PERDIF_RMSE ? "rmse" : "pairwise");
        if (o->solver_name)
            write_text(f, "solver", o->solver_name);
        if (o->reuse_walks)
            write_text(f, "reuse_walks", "1");
        if (o->reuse_tiles)
            fprintf(f, "reuse_tiles\t%zu\n", o->reuse_tiles);
        write_text(f, "projection", o->projection_name);
        write_text(f, "projection_backend",
                   o->projection == PERDIF_PROJECTION_AUTO ? perdif_projection_backend() : "portable");
        fprintf(f, "diagnostics\t%d\n", o->diagnostics);
    } else if (o->save_scores) {
        fprintf(f, "validation_step\t%d\n", VALIDATION_STEP);
    }
    for (size_t i = 0; i < data->n_models; ++i) {
        char key[64];
        snprintf(key, sizeof(key), "model_%zu", i);
        write_text(f, key, data->models[i].name);
    }
    close_output(out);
}

void write_results(const options_t *o, const dataset_t *data, const result_t *results,
                   size_t workers) {
    char *params = join_path(o->output_dir, "model_parameters", "");
    char *scores = join_path(o->output_dir, o->selection ? "val_workspace" : "predictions", "");
    ensure_directory(params);
    if (!o->selection || o->save_scores)
        ensure_directory(scores);
    if (o->selection)
        write_validation(params, data, results, o->k);
    for (size_t i = 0; i < data->n_models; ++i) {
        const char *name = data->models[i].name;
        const result_t *r = &results[i];
        if (!o->selection) {
            write_matrix(open_output(params, name, ".theta"), r->theta, data->n_users, o->k + 1);
            write_matrix(open_output(params, name, ".mu"), r->mu, data->n_users, o->k);
            if (r->diagnostics)
                write_diagnostics(open_output(params, name, ".diagnostics.tsv"), r->diagnostics,
                                  r->solver_info, data->n_users);
            write_test(scores, name, data->n_users, r->metrics);
        }
        if (o->save_scores) {
            char stem[64];
            if (o->selection)
                snprintf(stem, sizeof(stem), "w%zu_step_%d", i, VALIDATION_STEP);
            else
                snprintf(stem, sizeof(stem), "w%zu", i);
            size_t count = o->selection ? data->train.count : data->test.count;
            write_matrix(open_output(scores, stem, ".pred"), r->scores, data->n_users, count);
        }
    }
    write_metadata(o, data, workers);
    free(scores);
    free(params);
}
