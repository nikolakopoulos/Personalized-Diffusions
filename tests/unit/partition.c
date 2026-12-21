// Check benchmark-only layouts against a scatter on the original input.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "partition.h"

#include <assert.h>

enum { N = 37, LANES = 8, TARGET = 15, VALUES = N * LANES };

static void check(int empty) {
    // Unit maximum row sum. Include nonadjacent duplicates, a self-loop,
    // isolated nodes and sources in the first and last blocks.
    uint64_t offsets[N + 1] = {0};
    const uint64_t ids[] = {TARGET, TARGET, 36, 2, 36, 0, TARGET};
    const double weights[] = {1, 1, .125, .25, .375, .5, 1};
    if (!empty) {
        offsets[1] = 1;
        offsets[2] = 2;
        offsets[3] = 5;
        for (size_t i = 4; i < N; ++i)
            offsets[i] = 6;
        offsets[N] = 7;
    }
    perdif_model *m;
    assert(perdif_model_create_ex(&m, N, offsets[N], offsets, ids, weights,
                                  PERDIF_TRAVERSAL_PULL) == PERDIF_OK);
    assert(!pd_partition_create(m, PD_TILED, 0));
    assert(!pd_partition_create(m, (pd_partition_kind)-1, 1));

    // Lane 0 adds two half-ULPs after one, lane 1 adds them before the
    // diagonal's one. Reversing sources or moving the diagonal changes a bit.
    double x[VALUES] = {0}, expected[VALUES] = {0}, stay[N], y[VALUES];
    x[0] = 1;
    x[LANES] = x[(N - 1) * LANES] = 0x1p-53;
    x[1] = x[LANES + 1] = 0x1p-53;
    x[TARGET * LANES + 1] = 1;
    for (size_t i = 0; i < N; ++i) {
        double sum = 0;
        for (size_t l = 2; l < LANES; ++l)
            x[LANES * i + l] = (i + l) / 64.0;
        for (size_t j = offsets[i]; j < offsets[i + 1]; ++j) {
            sum += weights[j];
            for (size_t l = 0; l < LANES; ++l)
                expected[LANES * ids[j] + l] += x[LANES * i + l] * weights[j];
        }
        stay[i] = 1 - sum;
    }
    for (size_t j = 0; j < VALUES; ++j)
        expected[j] += x[j] * stay[j / LANES];
    if (!empty) {
        assert(expected[TARGET * LANES] == 1);
        assert(expected[TARGET * LANES + 1] == 1 + 0x1p-52);
    }

    size_t sizes[] = {1, 3, 8, N, SIZE_MAX};
    for (int kind = PD_DESTINATION; kind <= PD_REORDERED; ++kind) {
        for (size_t b = 0; b < sizeof(sizes) / sizeof(*sizes); ++b) {
            pd_partition *p = pd_partition_create(m, kind, sizes[b]);
            assert(p && pd_partition_bytes(p));
            for (size_t j = 0; j < VALUES; ++j)
                y[j] = -1;
            pd_partition_step(p, x, y);
            for (size_t j = 0; j < VALUES; ++j)
                assert(y[j] == expected[j]);
            pd_partition_free(p);
        }
    }
    perdif_model_free(m);
}

int main(void) {
    check(0);
    check(1);
    return 0;
}
