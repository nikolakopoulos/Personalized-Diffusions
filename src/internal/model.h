#ifndef PD_MODEL_H
#define PD_MODEL_H

#include <perdif/perdif.h>

// A stable transpose used only for opt-in batched gathers.
enum { PD_EDGE_SAMPLES = 64 };
typedef struct {
    uint64_t *offsets, *sources;
    double *weights;
    size_t samples, source[PD_EDGE_SAMPLES];
} pd_incoming;

// Outgoing CSR. The diagonal correction stays separate to avoid inserting
// an extra edge into every row. The model never owns per-user scratch space.
struct perdif_model {
    size_t n;
    uint64_t *offsets, *columns;
    double *weights, *stay;
    pd_incoming *incoming;
};

void pd_advance(const perdif_model *model, const double *x, double *y);

int pd_valid_theta(size_t k, const double *theta);
void pd_continuation(const double *theta, size_t k, double *mu);

#endif
