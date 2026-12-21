// Concurrent use of one immutable model and tile with independent workspaces.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <perdif/perdif.h>
#include <pthread.h>
#include <stdio.h>

enum { N = 11, K = 4, USERS = 19, THREADS = 5, ROUNDS = 24 };
#define OK(call) assert((call) == PERDIF_OK)

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static size_t waiting;

typedef struct {
    const perdif_walk_tile *tile;
    size_t width;
} worker;

static void *exercise(void *arg) {
    const worker *w = arg;
    perdif_workspace *ws;
    OK(perdif_workspace_create_ex(&ws, N + 1, K, w->width,
                                  PERDIF_KERNEL_NATIVE, PERDIF_KERNEL_NATIVE));
    // A one-shot barrier also works on platforms without pthread_barrier_t.
    assert(!pthread_mutex_lock(&lock));
    if (++waiting == THREADS)
        assert(!pthread_cond_broadcast(&ready));
    while (waiting < THREADS)
        assert(!pthread_cond_wait(&ready, &lock));
    assert(!pthread_mutex_unlock(&lock));

    for (size_t r = 0; r < ROUNDS; ++r) {
        uint64_t history[USERS][2], cv[USERS][2], items[USERS][2];
        perdif_query train[USERS], test[USERS];
        double theta[USERS * (K + 1)], scores[USERS * 2];
        perdif_reuse_status reuse[USERS];
        for (size_t i = 0; i < USERS; ++i) {
            size_t v = (r + i + w->width) % N, step = 1 + (r + i) % K;
            history[i][0] = (v + N - step) % N;
            history[i][1] = cv[i][0] = v;
            cv[i][1] = N; // Unreachable. The cycle hits v exactly once.
            items[i][0] = (v + step) % N;
            items[i][1] = i % 2 ? v : N; // Half the rows require exact tie replay.
            train[i] = (perdif_query){{history[i], 1}, {cv[i], 2}};
            test[i] = (perdif_query){{history[i], 2}, {items[i], 2}};
        }
        OK(perdif_fit_score_tiled(w->tile, ws, train, test, USERS, PERDIF_SINGLE_BEST,
                                  PERDIF_RMSE, theta, NULL, scores, PERDIF_SOLVER_PROJECTED,
                                  PERDIF_PROJECTION_AUTO, NULL, NULL, reuse));
        for (size_t i = 0; i < USERS; ++i) {
            assert(theta[i * (K + 1) + 1 + (r + i) % K] == 1.0);
            assert(scores[2 * i] == 0.5 && scores[2 * i + 1] == (i % 2 ? 0.5 : 0));
            assert(reuse[i] == (i % 2 ? PERDIF_REUSE_TIE : PERDIF_REUSE_APPLIED));
        }
    }
    perdif_workspace_free(ws);
    return NULL;
}

int main(void) {
    uint64_t offsets[N + 2], ids[N];
    double weights[N];
    for (size_t i = 0; i < N; ++i) {
        offsets[i] = i;
        ids[i] = (i + 1) % N;
        weights[i] = 1;
    }
    offsets[N] = offsets[N + 1] = N;
    perdif_model *model;
    perdif_workspace *ws;
    perdif_walk_tile *tile;
    OK(perdif_model_create_ex(&model, N + 1, N, offsets, ids, weights, PERDIF_TRAVERSAL_AUTO));
    OK(perdif_workspace_create(&ws, N + 1, K));
    OK(perdif_walk_tile_create(&tile, model, ws, (perdif_items){ids, N}));
    perdif_workspace_free(ws);

    pthread_t threads[THREADS];
    worker workers[THREADS] = {{tile, 0}, {tile, 1}, {tile, 4}, {tile, 8}, {tile, 16}};
    for (size_t i = 0; i < THREADS; ++i)
        assert(!pthread_create(&threads[i], NULL, exercise, &workers[i]));
    for (size_t i = 0; i < THREADS; ++i)
        assert(!pthread_join(threads[i], NULL));
    perdif_walk_tile_free(tile);
    perdif_model_free(model);
    printf("Verified %d concurrent tiled queries.\n", THREADS * ROUNDS * USERS);
    return 0;
}
