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
#include "input_threads.h"

typedef struct {
    const char *path;
    FILE *file;
    char *line, *next;
    size_t capacity, row, length;
    int io_error;
} reader_t;

static void *resize(void *array, size_t count, size_t size) {
    void *result = realloc(array, product(count, size));
    if (!result)
        fail("Cannot grow input arrays");
    return result;
}

static reader_t reader(const char *path) {
    FILE *file = fopen(path, "r");
    return (reader_t){.path = path, .file = file, .io_error = file ? 0 : errno};
}

static void close_reader(reader_t *r) {
    if (r->file && fclose(r->file) && !r->io_error)
        r->io_error = errno;
    free(r->line);
}

static bool read_row(reader_t *r) {
    if (!r->file)
        return false;
    ssize_t length = getline(&r->line, &r->capacity, r->file);
    if (length < 0) {
        if (!feof(r->file) || ferror(r->file))
            r->io_error = errno ? errno : EIO;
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

static const char bad_index[] = "expected a positive one-based index";

// Convert one-based item and user IDs to array indices exactly once.
static bool read_index(reader_t *r, uint64_t *id) {
    char *start = r->next;
    errno = 0;
    uintmax_t value = strtoumax(start, &r->next, 10);
    if (errno || *start == '-' || !value || value > UINT64_MAX || !strchr(separators, *r->next))
        return false;
    r->next += strspn(r->next, separators);
    *id = value - 1;
    return true;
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
            if (!read_index(&r, &matrix.columns[matrix.nnz]))
                fail("%s:%zu: %s", path, r.row, bad_index);
            double value = read_weight(&r);
            if (weighted)
                matrix.weights[matrix.nnz] = value;
            ++matrix.nnz;
        }
        matrix.offsets[r.row] = matrix.nnz;
    }
    close_reader(&r);
    if (r.io_error)
        fail("%s: %s", path, strerror(r.io_error));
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
static const char *load_candidates(reader_t *r, split_t *split, size_t users, size_t items,
                                   uint64_t *source_hash) {
    split->candidates = allocate(users, sizeof(*split->candidates));
    size_t capacity = 0;
    while (read_row(r)) {
        if (source_hash)
            *source_hash = cache_hash(*source_hash, r->line, r->length);
        if (r->row > capacity) {
            capacity = capacity ? product(capacity, 2) : 8;
            for (size_t u = 0; u < users; ++u)
                split->candidates[u] = resize(split->candidates[u], capacity, sizeof(uint64_t));
        }
        size_t u = 0;
        while (more_pairs(r)) {
            uint64_t user, item;
            if (!read_index(r, &user))
                return bad_index;
            if (u >= users || user != u)
                return "expected users in ascending ID order";
            if (!read_index(r, &item))
                return bad_index;
            if (item >= items)
                return "candidate item ID exceeds item model size";
            split->candidates[u++][r->row - 1] = item;
        }
        if (u != users)
            return "expected one candidate for each user";
    }
    if (r->row < 2)
        return "expected a target row and at least one negative row";
    split->count = r->row;
    return NULL;
}

// Defer errors until all input threads have returned. Paths remain owned by
// the caller, and formatting system errors never needs a shared worker buffer.
typedef struct {
    const char *path, *message;
    size_t row;
    uint64_t id;
    int io_error;
} input_error_t;

static void check_input(input_error_t e) {
    if (e.io_error)
        fail("%s: %s", e.path, strerror(e.io_error));
    if (!e.message)
        return;
    if (e.id)
        fail("%s:%zu: %s %" PRIu64, e.path, e.row, e.message, e.id);
    if (e.row)
        fail("%s:%zu: %s", e.path, e.row, e.message);
    fail("%s: %s", e.path, e.message);
}

// Each loader owns one split, including its history marks and timing
// counters. Model dimensions and user counts are fixed before either starts.
typedef struct {
    split_t *split;
    const char *candidates;
    char *cache, *ratings, *history_cache;
    matrix_t history;
    size_t users, items;
    bool parallel_check, profile, hit;
    uint64_t source_hash;
    candidate_profile_t times;
    input_error_t error;
} candidate_task_t;

static input_error_t validate_split(const candidate_task_t *t, size_t *seen) {
    const split_t *split = t->split;
    for (size_t u = 0; u < t->users; ++u) {
        if (split->offsets[u] == split->offsets[u + 1])
            return (input_error_t){t->ratings, "expected at least one interaction", u + 1, 0, 0};
        for (size_t j = split->offsets[u]; j < split->offsets[u + 1]; ++j) {
            uint64_t item = split->items[j];
            if (item >= t->items)
                return (input_error_t){t->ratings, "out-of-range item ID", u + 1, item + 1, 0};
            if (seen[item] == u + 1)
                return (input_error_t){t->ratings, "duplicate item ID", u + 1, item + 1, 0};
            seen[item] = u + 1;
        }
        for (size_t j = 0; j < split->count; ++j) {
            uint64_t item = split->candidates[u][j];
            if (seen[item] == u + 1 || (j && item == split->candidates[u][0]))
                return (input_error_t){t->candidates, "invalid candidate for user", j + 1, u + 1, 0};
        }
    }
    return (input_error_t){0};
}

static void *read_candidates(void *arg) {
    candidate_task_t *t = arg;
    t->source_hash = CACHE_HASH_INIT;
    t->hit = t->cache && read_candidate_cache(t->cache, t->candidates, t->split, t->users,
                                               t->items, t->parallel_check,
                                               t->profile ? &t->times : NULL);
    if (!t->hit) {
        reader_t r = reader(t->candidates);
        const char *error = load_candidates(&r, t->split, t->users, t->items,
                                            t->cache ? &t->source_hash : NULL);
        close_reader(&r);
        if (error || r.io_error) {
            t->error = (input_error_t){r.path, error, r.row, 0, r.io_error};
            return NULL;
        }
    }
    double start = t->profile ? seconds() : 0;
    size_t *seen = allocate(t->items, sizeof(*seen));
    t->error = validate_split(t, seen);
    free(seen);
    if (t->profile)
        t->times.validation = seconds() - start;
    return NULL;
}

static void prepare_split(candidate_task_t *t, dataset_t *data, const options_t *options,
                          const char *name) {
    t->ratings = join_path(options->input_dir, name, "");
    if (options->cache_inputs)
        t->history_cache = cache_path(options->cache_dir, t->ratings);
    t->history = read_matrix(t->ratings, false, t->history_cache);
    if (data->n_users && t->history.rows != data->n_users)
        fail("%s: user count differs from the training matrix", t->ratings);
    data->n_users = t->history.rows;
    t->split->offsets = t->history.offsets;
    t->split->items = t->history.columns;
    t->users = data->n_users;
    t->items = data->n_items;
    t->cache = cache_path(options->cache_dir, t->candidates);
    t->profile = options->profile;
}

static void load_splits(dataset_t *data, const options_t *options, const char *cv) {
    size_t count = options->selection ? 1 : 2;
    candidate_task_t tasks[2] = {
        {.split = &data->train, .candidates = cv},
        {.split = &data->test, .candidates = data->test_path},
    };
    double start = options->profile ? seconds() : 0;
    for (size_t i = 0; i < count; ++i) {
        prepare_split(&tasks[i], data, options, i ? "R_full.csr" : "R.csr");
        // Assign one loader per split before adding a source check to each.
        // The calling thread counts towards the input budget.
        tasks[i].parallel_check = options->input_threads > count + i;
    }
    if (options->profile) {
        double now = seconds();
        data->history_seconds = now - start;
        start = now;
    }

    pthread_t thread;
    bool parallel = count == 2 && options->input_threads >= 2 &&
                    start_input_thread(&thread, read_candidates, &tasks[1]);
    data->split_workers = parallel ? 2 : 1;
    read_candidates(&tasks[0]);
    if (parallel)
        join_input_thread(thread);
    check_input(tasks[0].error);
    if (count == 2) {
        if (!parallel)
            read_candidates(&tasks[1]);
        check_input(tasks[1].error);
    }

    // No candidate or history file is published until both splits pass.
    // Keep writes and cache diagnostics in input order, even on cold runs.
    for (size_t i = 0; i < count; ++i) {
        candidate_task_t *t = &tasks[i];
        if (t->cache) {
            if (!t->hit)
                write_candidate_cache(t->cache, t->source_hash, t->split, t->users, t->items);
            fprintf(stderr, "Candidate cache %s: %s\n", t->hit ? "hit" : "wrote", t->candidates);
            free(t->cache);
        }
        if (options->profile) {
            double now = seconds();
            data->candidate_seconds += now - start;
            start = now;
            data->candidate_profile.source += t->times.source;
            data->candidate_profile.payload += t->times.payload;
            data->candidate_profile.validation += t->times.validation;
            data->candidate_profile.checksum_workers += t->times.checksum_workers;
        }
        finish_matrix(t->history_cache, t->ratings, &t->history);
        free(t->ratings);
        if (options->profile) {
            double now = seconds();
            data->history_seconds += now - start;
            start = now;
        }
    }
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

    if (options->cache_dir)
        ensure_directory(options->cache_dir);
    if (!options->selection) {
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
    }
    char *cv = join_path(dir, "CV.csr", "");
    load_splits(&data, options, cv);
    free(cv);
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
