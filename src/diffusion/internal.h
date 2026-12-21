#ifndef PD_DIFFUSION_INTERNAL_H
#define PD_DIFFUSION_INTERNAL_H

#include "internal/model.h"
#include "optimization/fit.h"
#include "diffusion/simd.h"

enum { WIDTH = 8, MAX_WIDTH = 16 };

struct perdif_workspace {
    size_t nodes, k, capacity;
    int adaptive;
    pd_simd push, pull;
    int sparse_only;
    double *state;
    // Lazy storage for one block of training walks and one reusable optimizer.
    double *walks;
    // Additional training landings on the test candidates, only for paired calls.
    double *heldout;
    size_t heldout_rows;
    size_t rows;
    perdif_strategy strategy;
    perdif_loss loss;
    pd_fit_workspace *fit;
};

struct perdif_walk_tile {
    const perdif_model *model;
    size_t k, count;
    uint64_t *ids;
    double *responses; // Sorted seed, then positive step, then destination.
};

// A block keeps the same stride for its entire walk. Never repack a live state.
static inline size_t pd_lanes(const perdif_workspace *w, size_t count) {
    if (count == 1)
        return 1;
    if (!w->adaptive)
        return w->capacity;
    return count <= 4 ? 4 : count <= WIDTH ? WIDTH : MAX_WIDTH;
}

void pd_advance_kernel(const perdif_model *m, size_t width, const double *x, double *y,
                       pd_simd push_backend, pd_simd pull_backend);
void pd_step(const perdif_model *m, const perdif_workspace *w, size_t width,
             const double *x, double *y);

// Portable reference for the isolated step benchmark.
void pd_advance_block(const perdif_model *m, size_t width, const double *x, double *y);

perdif_status pd_tile_score(const perdif_walk_tile *tile, uint64_t seed, perdif_items candidates,
                            const double *theta, double *scores);

#endif
