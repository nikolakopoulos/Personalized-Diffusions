// Optional local cache of the parsed, user-major candidate lists.
// The native-endian format is disposable. A different version or byte order
// falls back to the original text parser, just like a stale or damaged file.
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"

#define CACHE_V1 UINT64_C(0x504443414E440001)
enum { FORMAT, USERS, ITEMS, COUNT, SOURCE_HASH, HEADER_WORDS };

// MurmurHash64A (Austin Appleby, public domain). Chain a digest per input
// line or binary row. memcpy keeps word loads valid for unaligned buffers.
uint64_t candidate_hash(uint64_t seed, const void *bytes, size_t length) {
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

static bool matches_source(const char *source, uint64_t expected, size_t count) {
    FILE *file = fopen(source, "rb");
    if (!file)
        fail("%s: %s", source, strerror(errno));
    uint64_t hash = CANDIDATE_HASH_INIT;
    char *line = NULL;
    size_t capacity = 0, rows = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, file)) >= 0) {
        hash = candidate_hash(hash, line, (size_t)length);
        ++rows;
    }
    free(line);
    if (!feof(file) || fclose(file))
        fail("%s: cannot read candidate source", source);
    return hash == expected && rows == count;
}

static size_t id_width(size_t items) {
    return items <= UINT32_MAX ? sizeof(uint32_t) : sizeof(uint64_t);
}

// Read only the header until both the file dimensions and the source check
// out. The trailer is the checksum of the header and all candidate IDs.
static bool read_rows(FILE *file, const char *source, split_t *split, size_t users, size_t items) {
    uint64_t header[HEADER_WORDS], trailer;
    size_t overhead = sizeof(header) + sizeof(trailer);
    if (fread(header, sizeof(header), 1, file) != 1 ||
        header[FORMAT] != CACHE_V1 || header[USERS] != users || header[ITEMS] != items ||
        header[COUNT] < 2 || header[COUNT] > (SIZE_MAX - overhead) / sizeof(uint64_t) / users)
        return false;
    size_t count = (size_t)header[COUNT], width = id_width(items);
    struct stat st;
    if (fstat(fileno(file), &st) || st.st_size < 0 ||
        (uintmax_t)st.st_size != overhead + users * count * width ||
        !matches_source(source, header[SOURCE_HASH], count))
        return false;

    uint64_t hash = candidate_hash(CANDIDATE_HASH_INIT, header, sizeof(header));
    uint64_t **rows = allocate(users, sizeof(*rows));
    uint32_t *compact = items <= UINT32_MAX ? allocate(count, sizeof(*compact)) : NULL;
    for (size_t u = 0; u < users; ++u) {
        rows[u] = allocate(count, sizeof(*rows[u]));
        void *row = compact ? (void *)compact : (void *)rows[u];
        if (fread(row, width, count, file) != count)
            goto invalid;
        hash = candidate_hash(hash, row, count * width);
        for (size_t j = 0; j < count; ++j) {
            if (compact)
                rows[u][j] = compact[j];
            if (rows[u][j] >= items)
                goto invalid;
        }
    }
    if (fread(&trailer, sizeof(trailer), 1, file) != 1 || hash != trailer)
        goto invalid;
    free(compact);
    split->candidates = rows;
    split->count = count;
    return true;

invalid:
    for (size_t u = 0; u < users; ++u)
        free(rows[u]);
    free(rows);
    free(compact);
    return false;
}

bool read_candidate_cache(const char *path, const char *source, split_t *split, size_t users,
                          size_t items) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    bool hit = read_rows(file, source, split, users, items);
    fclose(file);
    return hit;
}

static bool write_rows(FILE *file, uint64_t source_hash, const split_t *split, size_t users,
                       size_t items) {
    size_t count = split->count, width = id_width(items);
    uint64_t header[HEADER_WORDS] = {CACHE_V1, users, items, count, source_hash};
    if (fwrite(header, sizeof(header), 1, file) != 1)
        return false;
    uint64_t hash = candidate_hash(CANDIDATE_HASH_INIT, header, sizeof(header));
    uint32_t *compact = items <= UINT32_MAX ? allocate(count, sizeof(*compact)) : NULL;
    for (size_t u = 0; u < users; ++u) {
        if (compact)
            for (size_t j = 0; j < count; ++j)
                compact[j] = (uint32_t)split->candidates[u][j];
        const void *row = compact ? (void *)compact : (void *)split->candidates[u];
        hash = candidate_hash(hash, row, count * width);
        if (fwrite(row, width, count, file) != count) {
            free(compact);
            return false;
        }
    }
    free(compact);
    return fwrite(&hash, sizeof(hash), 1, file) == 1;
}

void write_candidate_cache(const char *path, uint64_t source_hash, const split_t *split,
                           size_t users, size_t items) {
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
    bool written = write_rows(file, source_hash, split, users, items);
    if (fclose(file) || !written || rename(tmp, path)) {
        int err = errno;
        unlink(tmp);
        fail("%s: cannot save candidate cache: %s", path, strerror(err));
    }
    free(tmp);
}
