/* Compare sparse kernels on the same 16 queries regardless of SIMD or batch width. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "diffusion/internal.h"
#include "diffusion/simd.h"
#include "partition.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { QUERIES = 16 };
typedef struct {
    size_t width;
    pd_simd simd;
    int pull, adaptive;
    const char *layout;
    pd_partition_kind kind;
} method;

static const method methods[] = {
    {.adaptive = 1}, {.adaptive = 1, .pull = 1}, {.width = 1}, {.width = 4}, {.width = 8}, {.width = 16},
    {.width = 4, .pull = 1}, {.width = 8, .pull = 1}, {.width = 16, .pull = 1},
    {.width = 8, .simd = PD_SIMD_NEON}, {.width = 8, .simd = PD_SIMD_NEON, .pull = 1},
    {.width = 8, .simd = PD_SIMD_AVX2}, {.width = 8, .simd = PD_SIMD_AVX2, .pull = 1},
    {.width = 8, .simd = PD_SIMD_AVX512}, {.width = 8, .simd = PD_SIMD_AVX512, .pull = 1},
    {.width = 8, .layout = "destination", .kind = PD_DESTINATION},
    {.width = 8, .layout = "tiled", .kind = PD_TILED},
    {.width = 8, .layout = "reordered", .kind = PD_REORDERED},
};

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void *array(size_t count, size_t width) {
    if (count > SIZE_MAX / width)
        fail("Array too large");
    void *p = malloc(count * width);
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

// Same graph as propagation.c, including duplicate self-loops and an isolated node.
static perdif_model *graph(size_t n, size_t degree) {
    if (n - 1 > SIZE_MAX / degree)
        fail("Too many edges");
    size_t edges = (n - 1) * degree;
    uint64_t *offsets = array(n + 1, sizeof(*offsets));
    uint64_t *columns = array(edges, sizeof(*columns));
    double *weights = array(edges, sizeof(*weights));
    uint32_t state = 2019;
    for (size_t i = 0; i < n; ++i)
        offsets[i] = i * degree;
    offsets[n] = edges;
    for (size_t j = 0; j < edges; ++j) {
        state = 1664525u * state + 1013904223u;
        columns[j] = j < 2 ? 0 : ((uint64_t)state * (n - 1)) >> 32;
        weights[j] = 1 + (state >> 8) % 97;
    }
    perdif_model *m;
    perdif_status s = perdif_model_create_ex(&m, n, edges, offsets, columns, weights,
                                             PERDIF_TRAVERSAL_PULL);
    free(weights);
    free(columns);
    free(offsets);
    if (s != PERDIF_OK)
        fail(perdif_strerror(s));
    return m;
}

// Positive entries guarantee the same active sources in every lane grouping.
static double value(size_t row, size_t query) {
    return (1 + (11 * row + 13 * query) % 31) / 32.0;
}

// Direct scalar recurrence in source order on the normalized outgoing CSR.
static void reference(const perdif_model *m, size_t stride, double *expected) {
    memset(expected, 0, m->n * QUERIES * sizeof(*expected));
    for (size_t i = 0; i < m->n; i += stride) {
        double src[QUERIES];
        for (size_t q = 0; q < QUERIES; ++q)
            src[q] = value(i, q);
        for (size_t j = m->offsets[i]; j < m->offsets[i + 1]; ++j) {
            size_t dest = pd_id(m->columns, j, m->id_bytes);
            for (size_t q = 0; q < QUERIES; ++q)
                expected[QUERIES * dest + q] += src[q] * m->weights[j];
        }
    }
    for (size_t i = 0; i < m->n; i += stride)
        for (size_t q = 0; q < QUERIES; ++q)
            expected[QUERIES * i + q] += value(i, q) * m->stay[i];
}

static double verify(size_t n, size_t width, const double *y, const double *expected) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t l = 0; l < width; ++l) {
            double delta = fabs(y[width * i + l] - expected[QUERIES * i + l]);
            if (!isfinite(delta) || delta > 1e-12)
                fail("Output disagrees with scalar CSR");
            worst = fmax(worst, delta);
        }
    return worst;
}

static void advance(const perdif_model *m, const method *a, const pd_partition *p,
                    const perdif_workspace *workspace,
                    const double *x, double *y) {
    if (workspace)
        pd_step(m, workspace, workspace->capacity, x, y);
    else if (p)
        pd_partition_step(p, x, y);
    else
        pd_advance_kernel(m, a->width, x, y, a->simd, a->simd);
}

static void measure(const perdif_model *m, size_t degree, const method *a, size_t stride,
                    size_t steps, size_t rows, const double *expected) {
    perdif_model view = *m;
    pd_partition *p = NULL;
    double build = 0;
    perdif_workspace *workspace = NULL;
    if (a->adaptive) {
        if (perdif_workspace_create_ex(&workspace, m->n, 1, 0, PERDIF_KERNEL_AUTO,
                                       PERDIF_KERNEL_AUTO) != PERDIF_OK)
            fail("Cannot create adaptive workspace");
    } else if (a->layout) {
        double start = now();
        p = pd_partition_create(m, a->kind, rows);
        build = now() - start;
        if (!p)
            fail("Cannot build partition");
    }
    if (!a->pull && !a->layout) {
        view.incoming = NULL; // Borrow the same graph for forced push.
    }

    size_t w = workspace ? workspace->capacity : a->width;
    double *x = workspace ? workspace->state : array(m->n, 2 * w * sizeof(*x));
    double *y = x + m->n * w;
    double elapsed = 0, error = 0;
    for (size_t q = 0; q < QUERIES; q += w) {
        memset(x, 0, m->n * w * sizeof(*x));
        for (size_t i = 0; i < m->n; i += stride)
            for (size_t l = 0; l < w; ++l)
                x[w * i + l] = value(i, q + l);
        advance(&view, a, p, workspace, x, y);
        error = fmax(error, verify(m->n, w, y, expected + q));
        // Repeat a single step on fixed inputs. Include every group's time.
        double start = now();
        for (size_t r = 0; r < steps; ++r)
            advance(&view, a, p, workspace, x, y);
        elapsed += now() - start;
        error = fmax(error, verify(m->n, w, y, expected + q));
    }
    printf("%zu,%zu,%zu,%s,%zu,%s,%s,%zu,%d,%zu,%zu,%zu,%.12g,%.12g,%.4g\n",
           m->n, degree, (m->n - 1) * degree, stride == 1 ? "dense" : "sparse",
           1 + (m->n - 1) / stride, p ? "partition" : a->pull ? "pull" : "push",
           p ? a->layout : workspace ? "auto" : pd_simd_name(a->simd), w, QUERIES, steps, p ? rows : 0,
           p ? pd_partition_bytes(p) : 0, build, elapsed / steps, error);
    if (workspace)
        perdif_workspace_free(workspace);
    else
        free(x);
    pd_partition_free(p);
}

int main(int argc, char **argv) {
    const char *usage = "Usage: perdif_hardware nodes degree steps [block_rows [reverse=0|1]]";
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        puts(usage);
        return 0;
    }
    if (argc < 4 || argc > 6)
        fail(usage);
    size_t args[] = {0, 0, 0, 1024, 0};
    for (int i = 1; i < argc; ++i) {
        char *end;
        errno = 0;
        long v = strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || v < (i == 5 ? 0 : 1) || v > INT_MAX)
            fail(usage);
        args[i - 1] = (size_t)v;
    }
    size_t n = args[0], degree = args[1], reverse = args[4];
    if (degree < 2 || degree >= n || reverse > 1)
        fail(usage);
    perdif_model *m = graph(n, degree);
    double *expected = array(n, QUERIES * sizeof(*expected));
    size_t count = sizeof(methods) / sizeof(methods[0]);
    puts("nodes,degree,nnz,frontier,active_rows,traversal,backend,width,queries,steps,"
         "block_rows,partition_bytes,build_s,seconds_per_16,max_abs_error");
    for (size_t i = 0; i < 2; ++i) {
        size_t stride = i == reverse ? 16 : 1;
        reference(m, stride, expected);
        for (size_t j = 0; j < count; ++j) {
            const method *a = &methods[reverse ? count - j - 1 : j];
            if (a->simd == PD_SIMD_NONE || pd_simd_supported(a->simd))
                measure(m, degree, a, stride, args[2], args[3], expected);
        }
    }
    free(expected);
    perdif_model_free(m);
    return 0;
}
