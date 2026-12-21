#ifndef PERDIF_CLI_H
#define PERDIF_CLI_H

#include <perdif/perdif.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// The CLI follows the evaluation protocol of the original Yahoo example.
enum { TOP_N = 10, VALIDATION_STEP = 6, CHUNK = 8, MAX_CHUNK = 16 };

typedef struct {
    char *input_dir;
    char *output_dir;
    char *legacy_test;
    const char *cache_dir; // Optional, borrowed from argv.
    const char *strategy_name;
    const char *solver_name; // NULL when the default solver was implicit.
    const char *projection_name;
    const char *traversal_name;
    const char *width_name, *push_name, *pull_name;
    size_t batch_width;
    perdif_kernel push_kernel, pull_kernel;
    perdif_strategy strategy;
    perdif_loss loss;
    perdif_solver solver;
    perdif_projection projection;
    perdif_traversal traversal;
    size_t k, user_threads, total_threads;
    size_t input_threads; // Zero when omitted. One caller loads inputs by default.
    size_t reuse_tiles; // Maximum distinct validation targets per tile, or zero to disable.
    bool selection, save_scores, reference, diagnostics, reuse_walks;
    bool cache_inputs, profile;
} options_t;

typedef struct {
    char *name;
    perdif_model *model;
} item_model_t;

typedef struct {
    uint64_t *offsets, *items;
    size_t count;          // One target and count - 1 negatives per user.
    uint64_t **candidates; // Indexed by user, then by candidate.
} split_t;

// Candidate substage times are summed across splits, which can overlap.
typedef struct {
    double source, payload, validation;
    size_t checksum_workers;
} candidate_profile_t;

typedef struct {
    item_model_t *models;
    size_t n_models, n_items, n_users;
    split_t train, test;
    char *test_path;
    double model_seconds, history_seconds, candidate_seconds;
    candidate_profile_t candidate_profile;
    size_t split_workers;
} dataset_t;

typedef struct {
    double *theta, *mu, *scores;
    perdif_metrics *metrics; // Per test user or per validation step.
    perdif_diagnostics *diagnostics; // Optional, per fitted user.
    perdif_solver_info *solver_info; // Only for hull diagnostics.
} result_t;

int run_command(int argc, char **argv, bool selection);
options_t parse_options(int argc, char **argv, bool selection);
dataset_t load_dataset(const options_t *options);
void free_dataset(dataset_t *data);
void write_results(const options_t *options, const dataset_t *data, const result_t *results,
                   size_t workers);
void ensure_directory(const char *path);

size_t batch_chunk(const options_t *options, size_t nodes);
size_t *reuse_order(const dataset_t *data);
double seconds(void);

// Parsed text, before model normalization. Histories omit the weights.
typedef struct {
    size_t rows, nnz;
    uint64_t *offsets, *columns;
    double *weights;
    uint64_t source_hash;
    bool weighted, hit;
} matrix_t;

// Checksums cover the source bytes, including separators and line endings.
#define CACHE_HASH_INIT UINT64_C(0)
uint64_t cache_hash(uint64_t hash, const void *bytes, size_t length);
bool read_matrix_cache(const char *path, const char *source, matrix_t *matrix);
void write_matrix_cache(const char *path, const matrix_t *matrix);
bool read_candidate_cache(const char *path, const char *source, split_t *split, size_t users,
                          size_t items, bool parallel, candidate_profile_t *profile);
void write_candidate_cache(const char *path, uint64_t source_hash, const split_t *split,
                           size_t users, size_t items);

_Noreturn void fail(const char *format, ...);
void *allocate(size_t count, size_t size);
size_t product(size_t rows, size_t columns);
char *join_path(const char *dir, const char *name, const char *suffix);

#endif
