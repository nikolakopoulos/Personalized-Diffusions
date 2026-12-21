// Optional local caches of the parsed matrices and user-major candidate lists.
// The native-endian format is disposable. A different version or byte order
// falls back to the original text parser, just like a stale or damaged file.
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "input_threads.h"

#define CACHE_V1 UINT64_C(0x504443414E440001)
enum { FORMAT, USERS, ITEMS, COUNT, SOURCE_HASH, HEADER_WORDS };

// MurmurHash64A (Austin Appleby, public domain). Chain a digest per input
// line or binary row. memcpy keeps word loads valid for unaligned buffers.
uint64_t cache_hash(uint64_t seed, const void *bytes, size_t length) {
    const uint64_t m = UINT64_C(0xc6a4a7935bd1e995);
    const unsigned char *p = bytes;
    uint64_t h = seed ^ (length * m);
    while (length >= sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, p, sizeof(word));
        word *= m;
        word ^= word >> 47;
        h = (h ^ (word * m)) * m;
        p += sizeof(word);
        length -= sizeof(word);
    }
    if (length) {
        uint64_t tail = 0;
        for (size_t i = 0; i < length; ++i)
            tail |= (uint64_t)p[i] << (8 * i);
        h = (h ^ tail) * m;
    }
    h = (h ^ (h >> 47)) * m;
    return h ^ (h >> 47);
}

static bool matches_source(const char *source, uint64_t expected, size_t count, size_t pairs) {
    FILE *file = fopen(source, "rb");
    if (!file)
        return false; // Let the text reader report any source error.
    // Yahoo candidate lines span tens of KiB. Let stdio use larger reads
    // where supported. The checksum still consumes one exact line at a time.
    (void)setvbuf(file, NULL, _IOFBF, 256 * 1024);
    uint64_t hash = CACHE_HASH_INIT;
    char *line = NULL;
    size_t capacity = 0, rows = 0;
    uintmax_t bytes = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, file)) >= 0) {
        hash = cache_hash(hash, line, (size_t)length);
        bytes += (size_t)length;
        ++rows;
    }
    free(line);
    bool complete = feof(file) && !ferror(file);
    if (fclose(file) || !complete)
        return false;
    // Each parsed pair needs at least two characters. Even a sparse cache
    // file with a plausible length cannot inflate allocations past this bound.
    return hash == expected && rows == count && pairs <= bytes / 2;
}

static bool read_block(FILE *file, void *data, size_t size, uint64_t *hash) {
    if (size && fread(data, 1, size, file) != size)
        return false;
    *hash = cache_hash(*hash, data, size);
    return true;
}

static bool write_block(FILE *file, const void *data, size_t size, uint64_t *hash) {
    *hash = cache_hash(*hash, data, size);
    return !size || fwrite(data, 1, size, file) == size;
}

static size_t id_width(size_t items) {
    return items <= UINT32_MAX ? sizeof(uint32_t) : sizeof(uint64_t);
}

static void discard_rows(uint64_t **rows, size_t users) {
    if (rows) {
        for (size_t u = 0; u < users; ++u)
            free(rows[u]);
        free(rows);
    }
}

static uint64_t **decode_rows(FILE *file, const uint64_t *header, size_t users, size_t items) {
    size_t count = (size_t)header[COUNT], width = id_width(items);
    uint64_t trailer;
    uint64_t hash = cache_hash(CACHE_HASH_INIT, header, HEADER_WORDS * sizeof(*header));
    uint64_t **rows = allocate(users, sizeof(*rows));
    uint32_t *compact = items <= UINT32_MAX ? allocate(count, sizeof(*compact)) : NULL;
    for (size_t u = 0; u < users; ++u) {
        rows[u] = allocate(count, sizeof(*rows[u]));
        void *row = compact ? (void *)compact : (void *)rows[u];
        if (!read_block(file, row, count * width, &hash))
            goto invalid;
        // Check a whole row while widening the IDs. Keep the loop free
        // of early exits so a compiler can vectorize the common case.
        int invalid_id = 0;
        if (compact) {
            for (size_t j = 0; j < count; ++j) {
                rows[u][j] = compact[j];
                invalid_id |= compact[j] >= (uint32_t)items;
            }
        } else {
            for (size_t j = 0; j < count; ++j)
                invalid_id |= rows[u][j] >= items;
        }
        if (invalid_id)
            goto invalid;
    }
    if (fread(&trailer, sizeof(trailer), 1, file) != 1 || hash != trailer)
        goto invalid;
    free(compact);
    return rows;

invalid:
    discard_rows(rows, users);
    free(compact);
    return NULL;
}

typedef struct {
    const char *path;
    uint64_t expected;
    size_t count, pairs;
    bool valid;
    candidate_profile_t *profile;
} source_check_t;

static void *check_source(void *arg) {
    source_check_t *check = arg;
    double start = check->profile ? seconds() : 0;
    check->valid = matches_source(check->path, check->expected, check->count, check->pairs);
    if (check->profile)
        check->profile->source = seconds() - start;
    return NULL;
}

static bool read_rows(FILE *file, const char *source, split_t *split, size_t users, size_t items,
                      bool parallel, candidate_profile_t *profile) {
    uint64_t header[HEADER_WORDS];
    size_t overhead = sizeof(header) + sizeof(uint64_t);
    if (fread(header, sizeof(header), 1, file) != 1 ||
        header[FORMAT] != CACHE_V1 || header[USERS] != users || header[ITEMS] != items ||
        header[COUNT] < 2 || header[COUNT] > (SIZE_MAX - overhead) / sizeof(uint64_t) / users)
        return false;
    size_t count = (size_t)header[COUNT], width = id_width(items);
    struct stat st;
    if (fstat(fileno(file), &st) || st.st_size < 0 ||
        (uintmax_t)st.st_size != overhead + users * count * width)
        return false;

    // Before allocating from an unverified cache header, independently
    // bound its pair count by the length of a regular source file. For
    // streams or unknown lengths, finish the source check first as usual.
    source_check_t check = {.path = source, .expected = header[SOURCE_HASH],
                            .count = count, .pairs = users * count, .profile = profile};
    pthread_t thread;
    bool started = parallel && !stat(source, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
                   check.pairs <= (uintmax_t)st.st_size / 2 &&
                   start_input_thread(&thread, check_source, &check);
    if (!started) {
        check_source(&check);
        if (!check.valid)
            return false;
    }
    double start = profile ? seconds() : 0;
    uint64_t **rows = decode_rows(file, header, users, items);
    if (profile)
        profile->payload = seconds() - start;
    if (started) {
        join_input_thread(thread);
        if (profile)
            profile->checksum_workers = 1;
    }
    // A stale source invalidates even a perfectly intact payload.
    if (!check.valid || !rows) {
        discard_rows(rows, users);
        return false;
    }
    split->candidates = rows;
    split->count = count;
    return true;
}

bool read_candidate_cache(const char *path, const char *source, split_t *split, size_t users,
                          size_t items, bool parallel, candidate_profile_t *profile) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    bool hit = read_rows(file, source, split, users, items, parallel, profile);
    fclose(file);
    return hit;
}

static bool write_rows(FILE *file, uint64_t source_hash, const split_t *split, size_t users,
                       size_t items) {
    size_t count = split->count, width = id_width(items);
    uint64_t header[HEADER_WORDS] = {CACHE_V1, users, items, count, source_hash};
    if (fwrite(header, sizeof(header), 1, file) != 1)
        return false;
    uint64_t hash = cache_hash(CACHE_HASH_INIT, header, sizeof(header));
    uint32_t *compact = items <= UINT32_MAX ? allocate(count, sizeof(*compact)) : NULL;
    for (size_t u = 0; u < users; ++u) {
        if (compact)
            for (size_t j = 0; j < count; ++j)
                compact[j] = (uint32_t)split->candidates[u][j];
        const void *row = compact ? (void *)compact : (void *)split->candidates[u];
        if (!write_block(file, row, count * width, &hash)) {
            free(compact);
            return false;
        }
    }
    free(compact);
    return fwrite(&hash, sizeof(hash), 1, file) == 1;
}

static FILE *start_cache(const char *path, char **temporary) {
    // Rename only a completed file. Concurrent readers can keep the previous
    // file open, and concurrent writers never share a temporary file.
    char *tmp = allocate(strlen(path) + sizeof(".XXXXXX"), 1);
    sprintf(tmp, "%s.XXXXXX", path);
    int fd = mkstemp(tmp);
    if (fd < 0)
        fail("%s: cannot create cache file: %s", path, strerror(errno));
    FILE *file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        unlink(tmp);
        fail("%s: cannot open cache stream", path);
    }
    *temporary = tmp;
    return file;
}

static void finish_cache(const char *path, char *tmp, FILE *file, bool written) {
    if (fclose(file) || !written || rename(tmp, path)) {
        int err = errno;
        unlink(tmp);
        fail("%s: cannot save cache: %s", path, strerror(err));
    }
    free(tmp);
}

void write_candidate_cache(const char *path, uint64_t source_hash, const split_t *split,
                           size_t users, size_t items) {
    char *tmp;
    FILE *file = start_cache(path, &tmp);
    finish_cache(path, tmp, file, write_rows(file, source_hash, split, users, items));
}

// CSR rows retain their original order, duplicates and blank rows. Model
// weights are the raw doubles, so all traversals share the same cache entry.
#define MODEL_V1 UINT64_C(0x50444D4F444C0001)
#define HISTORY_V1 UINT64_C(0x5044484953540001)
enum { MATRIX_FORMAT, ROWS, NNZ, MATRIX_HASH, MATRIX_WORDS };

static bool read_csr(FILE *file, const char *source, matrix_t *m) {
    uint64_t header[MATRIX_WORDS], trailer;
    size_t base = sizeof(header) + sizeof(trailer) + sizeof(uint64_t); // offsets[0]
    size_t stride = sizeof(uint64_t) + (m->weighted ? sizeof(double) : 0);
    if (fread(header, sizeof(header), 1, file) != 1 ||
        header[MATRIX_FORMAT] != (m->weighted ? MODEL_V1 : HISTORY_V1) ||
        !header[ROWS] || header[ROWS] > (SIZE_MAX - base) / sizeof(uint64_t))
        return false;
    size_t rows = (size_t)header[ROWS];
    base += rows * sizeof(uint64_t);
    if (header[NNZ] > (SIZE_MAX - base) / stride)
        return false;

    struct stat st;
    size_t nnz = (size_t)header[NNZ];
    if (fstat(fileno(file), &st) || st.st_size < 0 ||
        (uintmax_t)st.st_size != base + nnz * stride ||
        !matches_source(source, header[MATRIX_HASH], rows, nnz))
        return false;

    uint64_t hash = cache_hash(CACHE_HASH_INIT, header, sizeof(header));
    uint64_t *offsets = allocate(rows + 1, sizeof(*offsets));
    uint64_t *columns = nnz ? allocate(nnz, sizeof(*columns)) : NULL;
    double *weights = m->weighted && nnz ? allocate(nnz, sizeof(*weights)) : NULL;
    if (!read_block(file, offsets, (rows + 1) * sizeof(*offsets), &hash) ||
        !read_block(file, columns, nnz * sizeof(*columns), &hash) ||
        (m->weighted && !read_block(file, weights, nnz * sizeof(*weights), &hash)) ||
        fread(&trailer, sizeof(trailer), 1, file) != 1 || hash != trailer ||
        offsets[0] || offsets[rows] != nnz)
        goto invalid;
    // The caller rechecks item IDs, weights and split invariants exactly as
    // for text input. Guarantee every row slice is safe to inspect first.
    for (size_t i = 0; i < rows; ++i)
        if (offsets[i] > offsets[i + 1])
            goto invalid;
    m->rows = rows;
    m->nnz = nnz;
    m->offsets = offsets;
    m->columns = columns;
    m->weights = weights;
    return true;

invalid:
    free(weights);
    free(columns);
    free(offsets);
    return false;
}

bool read_matrix_cache(const char *path, const char *source, matrix_t *m) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    bool hit = read_csr(file, source, m);
    fclose(file);
    return hit;
}

void write_matrix_cache(const char *path, const matrix_t *m) {
    char *tmp;
    FILE *file = start_cache(path, &tmp);
    uint64_t header[MATRIX_WORDS] = {m->weighted ? MODEL_V1 : HISTORY_V1,
                                     m->rows, m->nnz, m->source_hash};
    uint64_t hash = CACHE_HASH_INIT;
    bool written = write_block(file, header, sizeof(header), &hash) &&
                   write_block(file, m->offsets, (m->rows + 1) * sizeof(*m->offsets), &hash) &&
                   write_block(file, m->columns, m->nnz * sizeof(*m->columns), &hash) &&
                   (!m->weighted ||
                    write_block(file, m->weights, m->nnz * sizeof(*m->weights), &hash)) &&
                   fwrite(&hash, sizeof(hash), 1, file) == 1;
    finish_cache(path, tmp, file, written);
}
