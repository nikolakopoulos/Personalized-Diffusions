#ifndef PD_BENCHMARK_PARTITION_H
#define PD_BENCHMARK_PARTITION_H

#include "internal/model.h"

// Research layouts for one eight-lane propagation. All process every edge.
typedef enum {
    PD_DESTINATION, // Scatter in source order inside each destination block.
    PD_TILED,       // Split each block into source bands, then visit by destination.
    PD_REORDERED    // Pull destinations in each block by their first source.
} pd_partition_kind;

typedef struct pd_partition pd_partition;

// Borrow an immutable model with a stable incoming index (optional if empty).
// Requires 32-bit node IDs and a positive block size, clamped to the node count.
// Invalid input or allocation failure returns NULL. Disjoint x and y have 8*n
// doubles each. Bytes count the partition's retained storage only.
pd_partition *pd_partition_create(const perdif_model *m, pd_partition_kind kind, size_t block_rows);
size_t pd_partition_bytes(const pd_partition *p);
void pd_partition_free(pd_partition *p);
void pd_partition_step(const pd_partition *p, const double *x, double *y);

#endif
