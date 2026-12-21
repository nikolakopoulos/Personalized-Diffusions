#ifndef PD_MODEL_H
#define PD_MODEL_H

#include <perdif/perdif.h>

// Edge endpoints are node IDs, independent of the number of edges. Select a
// width from the largest possible ID before filling either orientation. The
// caller's CSR and our row offsets always use uint64_t.
static inline size_t pd_id_bytes(uint64_t nodes) {
    if (nodes - 1 <= UINT16_MAX)
        return sizeof(uint16_t);
    if (nodes - 1 <= UINT32_MAX)
        return sizeof(uint32_t);
    return sizeof(uint64_t);
}

static inline uint64_t pd_id(const void *ids, size_t j, size_t bytes) {
    if (bytes == sizeof(uint16_t))
        return ((const uint16_t *)ids)[j];
    if (bytes == sizeof(uint32_t))
        return ((const uint32_t *)ids)[j];
    return ((const uint64_t *)ids)[j];
}

static inline void pd_store_id(void *ids, size_t j, size_t bytes, uint64_t id) {
    if (bytes == sizeof(uint16_t))
        ((uint16_t *)ids)[j] = (uint16_t)id;
    else if (bytes == sizeof(uint32_t))
        ((uint32_t *)ids)[j] = (uint32_t)id;
    else
        ((uint64_t *)ids)[j] = id;
}

// A stable transpose used only for opt-in batched gathers.
enum { PD_EDGE_SAMPLES = 64 };
typedef struct {
    uint64_t *offsets;
    void *sources;
    double *weights;
    size_t samples, source[PD_EDGE_SAMPLES];
} pd_incoming;

// Outgoing CSR. The diagonal correction stays separate to avoid inserting
// an extra edge into every row. The model never owns per-user scratch space.
struct perdif_model {
    size_t n, id_bytes;
    uint64_t *offsets;
    void *columns;
    double *weights, *stay;
    pd_incoming *incoming;
};

void pd_advance(const perdif_model *model, const double *x, double *y);

int pd_valid_theta(size_t k, const double *theta);
void pd_continuation(const double *theta, size_t k, double *mu);

#endif
