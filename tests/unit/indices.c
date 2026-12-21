// Exercise wide endpoint dispatch without allocating billions of rows.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "diffusion/internal.h"
#include <assert.h>
#include <stdlib.h>

static void check_width(size_t bytes, uint64_t largest) {
    void *ids = malloc(2 * bytes);
    assert(ids);
    pd_store_id(ids, 0, bytes, largest);
    pd_store_id(ids, 1, bytes, 1);
    assert(pd_id(ids, 0, bytes) == largest);
    assert(pd_id(ids, 1, bytes) == 1);

    // Two reciprocal edges. The transpose has the same layout.
    pd_store_id(ids, 0, bytes, 1);
    pd_store_id(ids, 1, bytes, 0);
    uint64_t offsets[] = {0, 1, 2};
    double weights[] = {1, 1}, stay[] = {0, 0};
    perdif_model m = {.n = 2, .id_bytes = bytes, .offsets = offsets, .columns = ids,
                      .weights = weights, .stay = stay};
    pd_incoming in = {.offsets = offsets, .sources = ids, .weights = weights};
    double x[2 * WIDTH] = {0}, y[2 * WIDTH];
    x[0] = 1;
    pd_advance(&m, x, y);
    assert(y[0] == 0 && y[1] == 1);
    x[WIDTH + 1] = 1;
    for (int pull = 0; pull <= 1; ++pull) {
        m.incoming = pull ? &in : NULL;
        pd_advance_block(&m, WIDTH, x, y);
        for (size_t i = 0; i < WIDTH; ++i) {
            assert(y[i] == x[i + WIDTH]);
            assert(y[i + WIDTH] == x[i]);
        }
    }
    free(ids);
}

int main(void) {
    assert(pd_id_bytes(1) == 2);
    assert(pd_id_bytes(UINT16_MAX + 1ULL) == 2);
    assert(pd_id_bytes(UINT16_MAX + 2ULL) == 4);
    assert(pd_id_bytes(UINT32_MAX + 1ULL) == 4);
    assert(pd_id_bytes(UINT32_MAX + 2ULL) == 8);
    check_width(2, UINT16_MAX);
    check_width(4, UINT32_MAX);
    check_width(8, UINT64_MAX - 1);
    return 0;
}
