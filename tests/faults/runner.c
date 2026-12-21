// This binary links its own copies of the library and candidate cache.
// No hooks are compiled into PerDif or its commands.
#undef calloc
#undef malloc
#undef realloc
#undef free
#undef fdopen
#undef fread
#undef fwrite
#undef pthread_create
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "cli.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <setjmp.h>
#include <string.h>
#include <unistd.h>

enum operation { NONE, HEAP, STREAM, READ, WRITE, THREAD };
static enum operation target;
static size_t fail_at, calls, live, retries;

static void arm(enum operation op, size_t index) {
    target = op;
    fail_at = index;
    calls = 0;
}

static bool reject(enum operation op) {
    return target == op && ++calls == fail_at;
}

// Count only library allocations. A successful realloc of a live block
// replaces one owner. A rejected realloc must leave that owner intact.
static void *record(void *ptr, bool fresh) {
    assert(ptr);
    if (target == HEAP && fresh)
        ++live;
    return ptr;
}

void *test_calloc(size_t count, size_t bytes) {
    return reject(HEAP) ? NULL : record(calloc(count, bytes), true);
}

void *test_malloc(size_t bytes) {
    return reject(HEAP) ? NULL : record(malloc(bytes), true);
}

void *test_realloc(void *ptr, size_t bytes) {
    bool fresh = !ptr;
    return reject(HEAP) ? NULL : record(realloc(ptr, bytes), fresh);
}

void test_free(void *ptr) {
    if (target == HEAP && ptr) {
        assert(live);
        --live;
    }
    free(ptr);
}

// Repeat only the failed call, preserving its model and workspace. Require
// constructors to return a null handle on failure.
#define RETRY(call, invariant) do {                           \
    perdif_status status = (call);                            \
    if (status != PERDIF_OK) {                                \
        assert(status == PERDIF_OUT_OF_MEMORY && (invariant)); \
        ++retries;                                            \
        assert((call) == PERDIF_OK);                          \
    }                                                         \
} while (0)

// Three sets of step weights, plus two and four candidate scores.
enum { OUTPUTS = 3 + (3 + 2) + (3 + 4) };

static void exercise(double results[OUTPUTS]) {
    const uint64_t offsets[] = {0, 1, 2, 3, 4, 5, 6}, ids[] = {1, 2, 3, 4, 5, 0};
    const double weights[] = {1, 1, 1, 1, 1, 1};
    // A non-null initial value detects constructors that forget to clear *out.
    max_align_t sentinel;
    perdif_model *m = (void *)&sentinel, *joint = (void *)&sentinel;
    perdif_workspace *w = (void *)&sentinel;
    perdif_walk_tile *tile = (void *)&sentinel;
    const uint64_t updated[] = {0, 1};
    perdif_query train = {{updated, 1}, {ids, 4}}, test = {{updated, 2}, {ids + 1, 4}};
    RETRY(perdif_model_create_ex(&m, 6, 6, offsets, ids, weights, PERDIF_TRAVERSAL_AUTO), !m);
    RETRY(perdif_model_bipartite(&joint, m, 1, &train.history, 0.5), !joint);
    assert(perdif_model_size(joint) == 7);
    perdif_model_free(joint);
    RETRY(perdif_workspace_create(&w, 6, 2), !w);
    RETRY(perdif_walk_tile_create(&tile, m, w, train.candidates), !tile);
    RETRY(perdif_fit(m, train.history, train.candidates, 2, PERDIF_DICTIONARY,
                     PERDIF_PAIRWISE, results, NULL), true);

    // Start with the explicit design, then grow both training and held-out
    // buffers on the same workspace and switch to the reduced Gram.
    for (size_t i = 0; i < 2; ++i) {
        train.candidates.count = test.candidates.count = i ? 4 : 2;
        double *theta = results + 3 + i * 5;
        RETRY(perdif_fit_score_tiled(tile, w, &train, &test, 1, PERDIF_DICTIONARY,
                                     PERDIF_PAIRWISE, theta, NULL, theta + 3, PERDIF_SOLVER_HULL,
                                     PERDIF_PROJECTION_AUTO, NULL, NULL, NULL), true);
    }
    perdif_walk_tile_free(tile);
    perdif_workspace_free(w);
    perdif_model_free(m);
    assert(!live);
}

static void allocations(void) {
    double expected[OUTPUTS] = {0};
    arm(HEAP, 0);
    exercise(expected);
    size_t count = calls;
    assert(count && !retries);
    for (size_t i = 1; i <= count; ++i) {
        double actual[OUTPUTS] = {0};
        arm(HEAP, i);
        exercise(actual);
        assert(retries == i);
        for (size_t j = 0; j < OUTPUTS; ++j)
            assert(fabs(expected[j] - actual[j]) < 1e-12);
    }
    printf("Recovered from %zu allocation failures.\n", count);
}

static int stream_fd;

FILE *test_fdopen(int fd, const char *mode) {
    stream_fd = fd;
    if (!reject(STREAM))
        return fdopen(fd, mode);
    errno = EMFILE;
    return NULL;
}

size_t test_fread(void *ptr, size_t bytes, size_t count, FILE *file) {
    if (!reject(READ))
        return fread(ptr, bytes, count, file);
    errno = EIO;
    return 0;
}

size_t test_fwrite(const void *ptr, size_t bytes, size_t count, FILE *file) {
    if (!reject(WRITE))
        return fwrite(ptr, bytes, count, file);
    errno = ENOSPC;
    return 0;
}

int test_thread(pthread_t *thread, const pthread_attr_t *attr, void *(*task)(void *), void *arg) {
    return reject(THREAD) ? EAGAIN : pthread_create(thread, attr, task, arg);
}

// Supply the three CLI dependencies used by cache.c. Catch the fatal path
// after it has removed the partial file, then release its path allocation.
static jmp_buf failed;
static char *temporary;

double seconds(void) { return 0; }

void *allocate(size_t count, size_t size) {
    void *p = calloc(count, size);
    assert(p);
    if (size == 1 && (target == WRITE || target == STREAM))
        temporary = p;
    return p;
}

_Noreturn void fail(const char *format, ...) {
    (void)format;
    assert((target == WRITE || target == STREAM) && calls == fail_at);
    assert(fcntl(stream_fd, F_GETFD) == -1 && errno == EBADF);
    assert(temporary && access(temporary, F_OK) == -1 && errno == ENOENT);
    free(temporary);
    temporary = NULL;
    longjmp(failed, 1);
}

static uint64_t write_source(const char *source, const char *first) {
    const char second[] = "2 5\n";
    FILE *file = fopen(source, "wb");
    assert(file && fputs(first, file) >= 0 && fputs(second, file) >= 0 && !fclose(file));
    uint64_t hash = cache_hash(CACHE_HASH_INIT, first, strlen(first));
    return cache_hash(hash, second, sizeof(second) - 1);
}

static void check_cache(const char *path, const char *source, size_t items, uint64_t expected) {
    split_t result = {0};
    candidate_profile_t profile = {0};
    bool hit = read_candidate_cache(path, source, &result, 1, items, target == THREAD, &profile);
    if (target == READ) {
        assert(!hit && calls == fail_at && !result.candidates);
        return;
    }
    if (target == THREAD)
        assert(calls == 1 && !profile.checksum_workers);
    assert(hit && result.count == 2);
    assert(result.candidates[0][0] == expected && result.candidates[0][1] == 4);
    free(result.candidates[0]);
    free(result.candidates);
}

static void cache(void) {
    char directory[] = "/tmp/perdif-faults-XXXXXX";
    assert(mkdtemp(directory));
    char path[64], source[64];
    snprintf(path, sizeof(path), "%s/entry", directory);
    snprintf(source, sizeof(source), "%s/source", directory);
    uint64_t hash = write_source(source, "1 2\n");

    uint64_t ids[] = {1, 4}, *rows[] = {ids};
    split_t split = {.count = 2, .candidates = rows};
    arm(NONE, 0);
    write_candidate_cache(path, hash, &split, 1, 6);
    ids[0] = 2; // A partially published replacement must never be visible.
    for (int i = 0; i <= 3; ++i) {
        arm(i ? WRITE : STREAM, i ? i : 1);
        if (!setjmp(failed)) {
            write_candidate_cache(path, hash, &split, 1, 6);
            assert(0 && "cache write unexpectedly succeeded");
        }
        arm(NONE, 0);
        check_cache(path, source, 6, 1);
    }
    for (int i = 1; i <= 3; ++i) {
        arm(READ, i);
        check_cache(path, source, 6, 1);
    }
    fprintf(stderr, "Simulating an unavailable checksum worker. ");
    arm(THREAD, 1);
    check_cache(path, source, 6, 1);
#if SIZE_MAX > UINT32_MAX
    // A candidate row can exercise 64-bit storage without a huge graph.
    arm(NONE, 0);
    hash = write_source(source, "1 4294967297\n");
    ids[0] = UINT64_C(1) << 32;
    write_candidate_cache(path, hash, &split, 1, ids[0] + 1);
    check_cache(path, source, ids[0] + 1, ids[0]);
#endif
    assert(!unlink(path) && !unlink(source) && !rmdir(directory));
}

int main(void) {
    allocations();
    cache();
    puts("Cache preservation, read failures and serial fallback verified.");
    return 0;
}
