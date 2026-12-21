#ifndef PERDIF_CLI_TILES_H
#define PERDIF_CLI_TILES_H

#include "cli.h"

// Each job owns order[from..end). No seeds means a fresh-history group.
typedef struct {
    size_t from, end;
    perdif_items seeds;
    size_t part, parts, slot; // Split jobs share one read-only tile per model.
} tile_job;

typedef struct {
    size_t *order;
    uint64_t *seeds;
    tile_job *jobs;
    size_t count, shared;
} tile_plan;

tile_plan plan_tiles(const dataset_t *data, size_t capacity, size_t workers);
void free_tiles(tile_plan *plan);

#endif
