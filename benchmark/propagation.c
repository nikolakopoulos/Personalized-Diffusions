/* Isolate one eight-lane step. Build this same driver against either revision. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "diffusion/internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void check(perdif_status status) {
    if (status != PERDIF_OK)
        fail(perdif_strerror(status));
}

static void *array(size_t count, size_t width) {
    if (count > SIZE_MAX / width)
        fail("Array too large");
    void *p = calloc(count, width);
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

// Leave the last node isolated. The first two edges are duplicate self-loops.
// Use high bits to select destinations even for graphs near a power of two.
static double graph(size_t n, size_t degree, uint64_t *offsets, uint64_t *columns,
                    double *weights, double *sums) {
    uint32_t state = 2019;
    double scale = 0;
    for (size_t i = 0; i + 1 < n; ++i) {
        offsets[i + 1] = offsets[i] + degree;
        for (size_t j = offsets[i]; j < offsets[i + 1]; ++j) {
            state = 1664525u * state + 1013904223u;
            columns[j] = j < 2 ? 0 : ((uint64_t)state * (n - 1)) >> 32;
            weights[j] = 1 + (state >> 8) % 97;
            sums[i] += weights[j];
        }
        scale = fmax(scale, sums[i]);
    }
    offsets[n] = offsets[n - 1];
    return scale;
}

// Independent scalar scatter on the supplied CSR. Normalize before each
// multiply, visit edges in source order and apply the diagonal correction last.
static void reference(size_t n, const uint64_t *offsets, const uint64_t *columns,
                      const double *weights, const double *sums, double scale,
                      const double *x, double *y) {
    memset(y, 0, WIDTH * n * sizeof(*y));
    for (size_t l = 0; l < WIDTH; ++l) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = offsets[i]; j < offsets[i + 1]; ++j)
                y[WIDTH * columns[j] + l] += x[WIDTH * i + l] * (weights[j] / scale);
        }
        for (size_t i = 0; i < n; ++i)
            y[WIDTH * i + l] += x[WIDTH * i + l] * (1 - sums[i] / scale);
    }
}

static double verify(size_t count, const double *result, const double *expected) {
    double maximum = 0;
    for (size_t j = 0; j < count; ++j) {
        double error = fabs(result[j] - expected[j]);
        if (!isfinite(error) || error > 1e-12)
            fail("Propagation disagrees with scalar CSR");
        maximum = fmax(maximum, error);
    }
    return maximum;
}

int main(int argc, char **argv) {
    const char *usage = "Usage: perdif_propagation [nodes [degree [repetitions]]]";
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        puts(usage);
        return 0;
    }
    if (argc > 4)
        fail(usage);
    size_t args[] = {4096, 16, 100};
    for (int i = 1; i < argc; ++i) {
        char *end;
        errno = 0;
        long x = strtol(argv[i], &end, 10);
        if (errno || *end || x < 1 || x > INT_MAX)
            fail(usage);
        args[i - 1] = (size_t)x;
    }
    size_t n = args[0], degree = args[1], repetitions = args[2];
    if (degree < 2 || degree >= n)
        fail("Use 2 <= degree < nodes");
    if (n - 1 > SIZE_MAX / degree)
        fail("Too many edges");
    size_t nnz = (n - 1) * degree;
    perdif_workspace *w;
    check(perdif_workspace_create(&w, n, 1));
    double *x = w->state, *y = x + WIDTH * n;
    double *expected = array(WIDTH * n, sizeof(*expected));
    uint64_t *offsets = array(n + 1, sizeof(*offsets));
    uint64_t *columns = array(nnz, sizeof(*columns));
    double *weights = array(nnz, sizeof(*weights));
    double *sums = array(n, sizeof(*sums));
    double scale = graph(n, degree, offsets, columns, weights, sums);

    puts("nodes,degree,nnz,frontier,active_rows,traversal,repetitions,seconds_per_step,max_abs_error");
    for (int pull = 0; pull <= 1; ++pull) {
        perdif_model *model;
        perdif_traversal traversal = pull ? PERDIF_TRAVERSAL_PULL : PERDIF_TRAVERSAL_PUSH;
        check(perdif_model_create_ex(&model, n, nnz, offsets, columns, weights, traversal));
        for (int dense = 0; dense <= 1; ++dense) {
            size_t active = 0;
            memset(x, 0, WIDTH * n * sizeof(*x));
            for (size_t i = 0; i < n; i += dense ? 1 : 16) {
                ++active;
                for (size_t l = 0; l < WIDTH; ++l)
                    x[WIDTH * i + l] = (11 * i + 13 * l) % 31 / 31.0;
            }
            reference(n, offsets, columns, weights, sums, scale, x, expected);
            pd_advance_block(model, WIDTH, x, y);
            double error = verify(WIDTH * n, y, expected);
            // Keep x fixed so sparse steps cannot become dense during timing.
            double start = now();
            for (size_t r = 0; r < repetitions; ++r)
                pd_advance_block(model, WIDTH, x, y);
            double elapsed = now() - start;
            error = fmax(error, verify(WIDTH * n, y, expected));
            printf("%zu,%zu,%zu,%s,%zu,%s,%zu,%.12g,%.3g\n", n, degree, nnz,
                   dense ? "dense" : "sparse", active, pull ? "pull" : "push",
                   repetitions, elapsed / repetitions, error);
        }
        perdif_model_free(model);
    }
    free(sums);
    free(weights);
    free(columns);
    free(offsets);
    free(expected);
    perdif_workspace_free(w);
    return 0;
}
