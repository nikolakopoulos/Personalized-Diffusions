/*
 PerDif text formats. A pair means (item, weight) for item models and
 histories, but (user, item) for validation and test targets.

 Original implementation by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
*/
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli.h"

typedef struct {
    const char *path;
    FILE *file;
    char *line, *next;
    size_t capacity, row, length;
} reader_t;

static void *resize(void *array, size_t count, size_t size) {
    void *result = realloc(array, product(count, size));
    if (!result)
        fail("Cannot grow input arrays");
    return result;
}

static reader_t reader(const char *path) {
    FILE *file = fopen(path, "r");
    if (!file)
        fail("%s: %s", path, strerror(errno));
    return (reader_t){.path = path, .file = file};
}

static bool read_row(reader_t *r) {
    ssize_t length = getline(&r->line, &r->capacity, r->file);
    if (length < 0) {
        if (!feof(r->file) || fclose(r->file))
            fail("%s: %s", r->path, strerror(errno));
        free(r->line);
        return false;
    }
    ++r->row;
    r->length = (size_t)length;
    r->next = r->line;
    return true;
}

static const char separators[] = " ,\t\r\n";

static bool more_pairs(reader_t *r) {
    r->next += strspn(r->next, separators);
    return *r->next != '\0';
}

// Convert one-based item and user IDs to array indices exactly once.
static uint64_t read_index(reader_t *r) {
    char *start = r->next;
    errno = 0;
    uintmax_t value = strtoumax(start, &r->next, 10);
    if (errno || *start == '-' || !value || value > UINT64_MAX || !strchr(separators, *r->next))
        fail("%s:%zu: expected a positive one-based index", r->path, r->row);
    r->next += strspn(r->next, separators);
    return value - 1;
}

static double read_weight(reader_t *r) {
    char *start = r->next;
    errno = 0;
    double weight = strtod(start, &r->next);
    if (errno || r->next == start || !isfinite(weight) || weight < 0 ||
        !strchr(separators, *r->next))
        fail("%s:%zu: expected a finite nonnegative weight", r->path, r->row);
    return weight;
}

static char *cache_path(const char *dir, const char *source) {
    const char *name = strrchr(source, '/');
    return dir ? join_path(dir, name ? name + 1 : source, ".pdc") : NULL;
}

// Preserve blank rows in item models. Histories are implicit, so parse
// their weights to check the format but retain only the item IDs.
static matrix_t read_matrix(const char *path, bool weighted, const char *cache) {
    matrix_t matrix = {.weighted = weighted, .source_hash = CACHE_HASH_INIT};
    if (cache && read_matrix_cache(cache, path, &matrix)) {
        matrix.hit = true;
        return matrix;
    }
    reader_t r = reader(path);
    size_t rows = 64, edges = 256;
    matrix.offsets = allocate(rows + 1, sizeof(*matrix.offsets));
    matrix.columns = allocate(edges, sizeof(*matrix.columns));
    if (weighted)
        matrix.weights = allocate(edges, sizeof(*matrix.weights));
    while (read_row(&r)) {
        if (cache)
            matrix.source_hash = cache_hash(matrix.source_hash, r.line, r.length);
        if (r.row > rows) {
            rows = product(rows, 2);
            matrix.offsets = resize(matrix.offsets, rows + 1, sizeof(*matrix.offsets));
        }
        while (more_pairs(&r)) {
            if (matrix.nnz == edges) {
                edges = product(edges, 2);
                matrix.columns = resize(matrix.columns, edges, sizeof(*matrix.columns));
                if (weighted)
                    matrix.weights = resize(matrix.weights, edges, sizeof(*matrix.weights));
            }
            matrix.columns[matrix.nnz] = read_index(&r);
            double value = read_weight(&r);
            if (weighted)
                matrix.weights[matrix.nnz] = value;
            ++matrix.nnz;
        }
        matrix.offsets[r.row] = matrix.nnz;
    }
    if (!r.row)
        fail("%s: empty input matrix", path);
    matrix.rows = r.row;
    return matrix;
}

// Publish only after the same model or split checks used on a cache hit.
static void finish_matrix(char *cache, const char *path, const matrix_t *matrix) {
    if (!cache)
        return;
    if (!matrix->hit)
        write_matrix_cache(cache, matrix);
    fprintf(stderr, "%s cache %s: %s\n", matrix->weighted ? "Model" : "History",
            matrix->hit ? "hit" : "wrote", path);
    free(cache);
}

static int compare_models(const void *a, const void *b) {
    const item_model_t *x = a, *y = b;
    return strcmp(x->name, y->name);
}

static void load_models(dataset_t *data, const char *directory, const options_t *options) {
    DIR *dir = opendir(directory);
    if (!dir)
        fail("%s: %s", directory, strerror(errno));
    char *cache_dir = NULL;
    if (options->cache_inputs) {
        // Model file names may be shared by the two commands.
        const char *kind = options->selection ? "validation" : "selected";
        cache_dir = join_path(options->cache_dir, kind, "");
        ensure_directory(cache_dir);
    }
    for (;;) {
        errno = 0;
        struct dirent *entry = readdir(dir);
        if (!entry) {
            if (errno)
                fail("%s: %s", directory, strerror(errno));
            break;
        }
        const char *name = entry->d_name;
        if (name[0] == '.' || !strstr(name, ".model"))
            continue;
        char *path = join_path(directory, name, "");
        char *cache = cache_path(cache_dir, path);
        matrix_t m = read_matrix(path, true, cache);
        if (data->n_items && data->n_items != m.rows)
            fail("%s: item models must have the same number of rows", path);
        data->n_items = m.rows;

        data->models = resize(data->models, data->n_models + 1, sizeof(*data->models));
        item_model_t *item = &data->models[data->n_models++];
        item->name = strdup(name);
        if (!item->name)
            fail("Cannot allocate model name");
        perdif_status status = perdif_model_create_ex(&item->model, m.rows, m.nnz, m.offsets,
                                                      m.columns, m.weights, options->traversal);
        if (status != PERDIF_OK)
            fail("%s: %s", path, perdif_strerror(status));
        finish_matrix(cache, path, &m);
        free(m.weights);
        free(m.columns);
        free(m.offsets);
        free(path);
    }
    closedir(dir);
    free(cache_dir);
    if (!data->n_models)
        fail("%s: no item models found (expected .model in filename)", directory);
    // Stable model ordering for tied metrics and saved prediction files.
    qsort(data->models, data->n_models, sizeof(*data->models), compare_models);
}

// Transpose from file order to contiguous, per-user candidate lists. Each
// list starts with the target. Repeated sampled negatives retain their order.
static void load_candidates(split_t *split, const char *path, size_t users, size_t items,
                            uint64_t *source_hash) {
    reader_t r = reader(path);
    split->candidates = allocate(users, sizeof(*split->candidates));
    size_t capacity = 0;
    while (read_row(&r)) {
        if (source_hash)
            *source_hash = cache_hash(*source_hash, r.line, r.length);
        if (r.row > capacity) {
            capacity = capacity ? product(capacity, 2) : 8;
            for (size_t u = 0; u < users; ++u)
                split->candidates[u] = resize(split->candidates[u], capacity, sizeof(uint64_t));
        }
        size_t u = 0;
        while (more_pairs(&r)) {
            if (u >= users || read_index(&r) != u)
                fail("%s:%zu: expected users in ascending ID order", path, r.row);
            uint64_t item = read_index(&r);
            if (item >= items)
                fail("%s:%zu: candidate item ID exceeds item model size", path, r.row);
            split->candidates[u++][r.row - 1] = item;
        }
        if (u != users)
            fail("%s:%zu: expected one candidate for each user", path, r.row);
    }
    if (r.row < 2)
        fail("%s: expected a target row and at least one negative row", path);
    split->count = r.row;
}

static split_t load_split(dataset_t *data, const char *ratings, const char *candidates,
                          const options_t *options) {
    double start = options->profile ? seconds() : 0;
    char *history_cache = options->cache_inputs ? cache_path(options->cache_dir, ratings) : NULL;
    matrix_t history = read_matrix(ratings, false, history_cache);
    if (data->n_users && history.rows != data->n_users)
        fail("%s: user count differs from the training matrix", ratings);
    data->n_users = history.rows;
    split_t split = {.offsets = history.offsets, .items = history.columns};
    if (options->profile) {
        double now = seconds();
        data->history_seconds += now - start;
        start = now;
    }
    char *cache = cache_path(options->cache_dir, candidates);
    bool hit = cache && read_candidate_cache(cache, candidates, &split, data->n_users, data->n_items);
    uint64_t source_hash = CACHE_HASH_INIT;
    if (!hit)
        load_candidates(&split, candidates, data->n_users, data->n_items, cache ? &source_hash : NULL);

    // Fail before starting any workers if labels leaked into a user history.
    size_t *seen = allocate(data->n_items, sizeof(*seen));
    for (size_t u = 0; u < data->n_users; ++u) {
        if (split.offsets[u] == split.offsets[u + 1])
            fail("%s:%zu: expected at least one interaction", ratings, u + 1);
        for (size_t j = split.offsets[u]; j < split.offsets[u + 1]; ++j) {
            uint64_t item = split.items[j];
            if (item >= data->n_items || seen[item] == u + 1)
                fail("%s:%zu: %s item ID %" PRIu64, ratings, u + 1,
                     item >= data->n_items ? "out-of-range" : "duplicate", item + 1);
            seen[item] = u + 1;
        }
        for (size_t j = 0; j < split.count; ++j) {
            uint64_t item = split.candidates[u][j];
            if (seen[item] == u + 1 || (j && item == split.candidates[u][0]))
                fail("%s:%zu: invalid candidate for user %zu", candidates, j + 1, u + 1);
        }
    }
    free(seen);
    if (cache) {
        if (!hit)
            write_candidate_cache(cache, source_hash, &split, data->n_users, data->n_items);
        fprintf(stderr, "Candidate cache %s: %s\n", hit ? "hit" : "wrote", candidates);
        free(cache);
    }
    if (options->profile) {
        double now = seconds();
        data->candidate_seconds += now - start;
        start = now;
    }
    finish_matrix(history_cache, ratings, &history);
    if (options->profile)
        data->history_seconds += seconds() - start;
    return split;
}

dataset_t load_dataset(const options_t *options) {
    dataset_t data = {0};
    const char *dir = options->input_dir;
    const char *models = options->selection ? "CV_item_models" : "selected_item_models";
    char *path = join_path(dir, models, "");
    double start = options->profile ? seconds() : 0;
    load_models(&data, path, options);
    if (options->profile)
        data.model_seconds = seconds() - start;
    free(path);

    char *ratings = join_path(dir, "R.csr", "");
    char *cv = join_path(dir, "CV.csr", "");
    if (options->cache_dir)
        ensure_directory(options->cache_dir);
    data.train = load_split(&data, ratings, cv, options);
    free(ratings);
    free(cv);
    if (!options->selection) {
        char *full = join_path(dir, "R_full.csr", "");
        data.test_path = join_path(dir, "TestSet.csr", "");
        if (options->legacy_test && access(data.test_path, F_OK) != 0 && errno == ENOENT &&
            access(options->legacy_test, F_OK) == 0) {
            fprintf(stderr, "Using legacy %s. Move it to %s.\n", options->legacy_test,
                    data.test_path);
            free(data.test_path);
            data.test_path = strdup(options->legacy_test);
            if (!data.test_path)
                fail("Cannot allocate test path");
        }
        data.test = load_split(&data, full, data.test_path, options);
        free(full);
    }
    printf("Loaded %zu users, %zu items, %zu model(s) from %s\n", data.n_users, data.n_items,
           data.n_models, dir);
    return data;
}

static void free_split(split_t split, size_t users) {
    if (split.candidates)
        for (size_t i = 0; i < users; ++i)
            free(split.candidates[i]);
    free(split.candidates);
    free(split.offsets);
    free(split.items);
}

void free_dataset(dataset_t *data) {
    free_split(data->train, data->n_users);
    free_split(data->test, data->n_users);
    free(data->test_path);
    for (size_t m = 0; m < data->n_models; ++m) {
        perdif_model_free(data->models[m].model);
        free(data->models[m].name);
    }
    free(data->models);
}
