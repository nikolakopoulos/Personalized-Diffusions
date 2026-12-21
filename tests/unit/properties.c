/* Seeded differential tests through the public API, independent of libc rand(). */
#include <math.h>
#include <perdif/perdif.h>
#include <stdio.h>
#include <stdlib.h>

enum { SEED = 2019, CASES = 32, NODES = 15, STEPS = 8, USERS = 32, CANDIDATES = 5 };

static uint32_t state;
static size_t trial, width, user;
static int traversal;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "seed=%zu traversal=%d width=%zu user=%zu line=%d failed %s\n", \
                SEED + trial, traversal, width, user, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static size_t draw(size_t limit) {
    state = 1664525u * state + 1013904223u;
    return ((uint64_t)state * limit) >> 32;
}

typedef struct {
    size_t n, steps, count;
    uint64_t offsets[NODES + 1], columns[NODES * NODES];
    double weights[NODES * NODES];
    uint64_t ids[NODES], order[USERS][NODES], candidates[USERS][CANDIDATES];
    perdif_query all[USERS], subset[USERS], catalog[USERS];
    long double landing[USERS][STEPS][NODES];
    double theta[USERS * STEPS];
} fixture;

static void generate(fixture *f) {
    state = SEED + trial;
    f->n = 5 + trial % (NODES - 4);
    f->steps = 1 + trial % STEPS;
    // Rotate the tail lengths so each occurs with at least one positive step.
    f->count = 17 + (trial + trial / 16) % 16;
    long double matrix[NODES][NODES] = {0}, scale = 0;
    size_t edges = 0;
    for (size_t i = 0; i < f->n; ++i) {
        // Leave a sink and an isolated node. Row zero has two parallel
        // edges separated by a self-loop. Include empty and zero-weight graphs.
        size_t degree = i == 0 ? 3 : draw(f->n + 1);
        if (trial == 1 || i >= f->n - 2)
            degree = 0;
        for (size_t j = 0; j < degree; ++j) {
            size_t dst = i == 0 ? (j != 1) : draw(f->n - 1);
            double weight = trial == 2 ? 0 : i == 0 ? 1 + draw(15) : draw(16);
            f->columns[edges] = dst;
            f->weights[edges++] = weight;
            matrix[i][dst] += weight;
        }
        f->offsets[i + 1] = edges;
        f->ids[i] = i;
        long double sum = 0;
        for (size_t j = 0; j < f->n; ++j)
            sum += matrix[i][j];
        scale = fmaxl(scale, sum);
    }
    // Use the full stochastic matrix. Its diagonal is the mass left after
    // all off-diagonal transitions, including any explicit self-loop mass.
    for (size_t i = 0; i < f->n; ++i) {
        matrix[i][i] = 1;
        for (size_t j = 0; j < f->n; ++j) {
            if (j != i && scale > 0) {
                matrix[i][j] /= scale;
                matrix[i][i] -= matrix[i][j];
            }
        }
    }
    for (size_t u = 0; u < f->count; ++u) {
        uint64_t *order = f->order[u], *ids = f->candidates[u];
        for (size_t i = 0; i < f->n; ++i) {
            size_t j = draw(i + 1);
            order[i] = order[j];
            order[j] = i;
        }
        size_t h = 1 + draw(f->n - 2);
        perdif_items history = {order, h};
        ids[0] = order[h];
        for (size_t j = 1; j < CANDIDATES; ++j)
            ids[j] = order[h + 1 + draw(f->n - h - 1)];
        ids[CANDIDATES - 1] = ids[1];
        f->all[u] = (perdif_query){history, {f->ids, f->n}};
        f->subset[u] = (perdif_query){history, {ids, CANDIDATES}};
        f->catalog[u] = (perdif_query){history, {NULL, 0}};
        for (size_t j = 0; j < h; ++j)
            f->landing[u][0][order[j]] = 1.0L / h;
        for (size_t k = 1; k < f->steps; ++k)
            for (size_t j = 0; j < f->n; ++j)
                for (size_t i = 0; i < f->n; ++i)
                    f->landing[u][k][j] += f->landing[u][k - 1][i] * matrix[i][j];
        double *theta = f->theta + u * f->steps;
        size_t length = u % 2 ? f->steps : 1 + draw(f->steps);
        double total = 0;
        for (size_t k = 0; k < length; ++k) {
            theta[k] = 1 + draw(31);
            total += theta[k];
        }
        for (size_t k = 0; k < length; ++k)
            theta[k] /= total;
    }
}

static long double score(const fixture *f, size_t u, const double *theta, size_t id) {
    long double sum = 0;
    for (size_t k = 0; k < f->steps; ++k)
        sum += theta[k] * f->landing[u][k][id];
    return sum;
}

static void check_walks(const fixture *f, const perdif_model *m, perdif_workspace *w) {
    double walks[USERS * STEPS * NODES], scores[USERS * NODES], subset[USERS * CANDIDATES];
    CHECK(perdif_walks_batch(m, w, f->all, f->count, walks) == PERDIF_OK);
    CHECK(perdif_score_batch(m, w, f->catalog, f->count, f->theta, scores) == PERDIF_OK);
    CHECK(perdif_score_batch(m, w, f->subset, f->count, f->theta, subset) == PERDIF_OK);
    for (user = 0; user < f->count; ++user) {
        const double *theta = f->theta + user * f->steps;
        for (size_t k = 0; k < f->steps; ++k) {
            long double mass = 0;
            for (size_t j = 0; j < f->n; ++j) {
                double p = walks[(user * f->steps + k) * f->n + j];
                CHECK(p >= 0 && fabsl(p - f->landing[user][k][j]) <= 1e-12L);
                mass += p;
            }
            CHECK(fabsl(mass - 1) <= 1e-12L);
        }
        for (size_t j = 0; j < f->n; ++j)
            CHECK(fabsl(scores[user * f->n + j] - score(f, user, theta, j)) <= 1e-12L);
        for (size_t j = 0; j < CANDIDATES; ++j)
            CHECK(fabsl(subset[user * CANDIDATES + j] -
                        score(f, user, theta, f->candidates[user][j])) <= 1e-12L);
    }
}

// For each feasible fit, the dual gap bounds the improvement attainable
// with any other feasible fit of the same convex problem.
static void check_fits(const fixture *f, const perdif_model *m, perdif_workspace *w) {
    enum { batch = 8 };
    double weights[batch * STEPS];
    perdif_diagnostics d[2][batch];
    for (int loss = PERDIF_RMSE; loss <= PERDIF_PAIRWISE; ++loss) {
        for (int s = PERDIF_SOLVER_PROJECTED; s <= PERDIF_SOLVER_HULL; ++s) {
            CHECK(perdif_fit_batch_with_solver(m, w, f->subset, batch, PERDIF_DICTIONARY,
                  loss, weights, NULL, s, PERDIF_PROJECTION_AUTO, d[s], NULL) == PERDIF_OK);
            for (user = 0; user < batch; ++user) {
                const double *theta = weights + user * f->steps;
                long double total = 0;
                for (size_t k = 0; k < f->steps; ++k) {
                    CHECK(theta[k] >= 0);
                    total += theta[k];
                }
                CHECK(fabsl(total - 1) <= 1e-12L);
                const uint64_t *ids = f->candidates[user];
                long double miss = 1 - score(f, user, theta, ids[0]), objective = miss * miss;
                for (size_t j = 1; j < CANDIDATES; ++j) {
                    long double r = score(f, user, theta, ids[j]);
                    if (loss == PERDIF_PAIRWISE)
                        r += miss;
                    objective += r * r;
                }
                CHECK(fabsl(d[s][user].objective - objective) <= 1e-12L);
                CHECK(isfinite(d[s][user].dual_gap) && d[s][user].dual_gap >= 0);
                if (d[s][user].reason == PERDIF_STOP_GAP)
                    CHECK(d[s][user].dual_gap <= 1e-12);
            }
        }
        for (user = 0; user < batch; ++user) {
            double delta = d[0][user].objective - d[1][user].objective;
            CHECK(delta <= d[0][user].dual_gap + 1e-12);
            CHECK(-delta <= d[1][user].dual_gap + 1e-12);
        }
    }
}

int main(void) {
    const size_t widths[] = {0, 1, 4, 8, 16};
    for (trial = 0; trial < CASES; ++trial) {
        fixture f = {0};
        generate(&f);
        for (traversal = PERDIF_TRAVERSAL_PUSH; traversal <= PERDIF_TRAVERSAL_AUTO; ++traversal) {
            perdif_model *m;
            CHECK(perdif_model_create_ex(&m, f.n, f.offsets[f.n], f.offsets, f.columns,
                                         f.weights, traversal) == PERDIF_OK);
            for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); ++i) {
                width = widths[i];
                perdif_workspace *w;
                CHECK(perdif_workspace_create_ex(&w, f.n, f.steps - 1, width,
                      PERDIF_KERNEL_NATIVE, PERDIF_KERNEL_NATIVE) == PERDIF_OK);
                check_walks(&f, m, w);
                if (width == 8 && traversal == PERDIF_TRAVERSAL_AUTO && f.steps > 1)
                    check_fits(&f, m, w);
                perdif_workspace_free(w);
            }
            perdif_model_free(m);
        }
    }
    printf("Dense reference checks passed for %d graphs, seeds %d through %d.\n",
           CASES, SEED, SEED + CASES - 1);
    return 0;
}
