// Schedule each distinct validation target once per model. The plan contains
// only indices, so all models and their workers can share it.
#include "tiles.h"

#include <stdlib.h>

typedef struct {
    uint64_t id;
    size_t users;
} target;

static int popular_first(const void *a, const void *b) {
    const target *x = a, *y = b;
    if (x->users != y->users)
        return x->users > y->users ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

// Input validation guarantees distinct histories and an unseen target.
// The library independently verifies the update on the seeded state.
static int eligible(const dataset_t *data, size_t u, size_t *marks) {
    const split_t *a = &data->train, *b = &data->test;
    if (b->offsets[u + 1] - b->offsets[u] != a->offsets[u + 1] - a->offsets[u] + 1)
        return 0;
    for (size_t j = a->offsets[u]; j < a->offsets[u + 1]; ++j)
        marks[a->items[j]] = u + 1;
    marks[a->candidates[u][0]] = u + 1;
    for (size_t j = b->offsets[u]; j < b->offsets[u + 1]; ++j)
        if (marks[b->items[j]] != u + 1)
            return 0;
    return 1;
}

tile_plan plan_tiles(const dataset_t *data, size_t capacity, size_t workers) {
    size_t users = data->n_users, items = data->n_items;
    size_t *marks = allocate(items, sizeof(*marks));
    size_t *counts = allocate(items, sizeof(*counts));
    size_t *seed = allocate(users, sizeof(*seed));
    size_t distinct = 0, fallback = 0;
    for (size_t u = 0; u < users; ++u) {
        if (eligible(data, u, marks)) {
            seed[u] = data->train.candidates[u][0];
            if (!counts[seed[u]]++)
                ++distinct;
        } else {
            seed[u] = items;
            ++fallback;
        }
    }
    free(marks);

    // Deal targets by descending popularity across bounded tiles. Make
    // enough independent jobs for the workers even for a large tile limit.
    size_t tiles = distinct ? 1 + (distinct - 1) / capacity : 0;
    if (tiles < workers)
        tiles = workers < distinct ? workers : distinct;
    size_t fresh = fallback ? 1 + (fallback - 1) / CHUNK : 0;
    tile_plan plan = {0};
    size_t chunks = 1 + (users - 1) / CHUNK;
    size_t fair = 1 + (chunks - 1) / workers;
    // Splitting adds at most floor(users / CHUNK) jobs, even with skew.
    plan.jobs = allocate(tiles + fresh + users / CHUNK, sizeof(*plan.jobs));
    plan.order = allocate(users, sizeof(*plan.order));
    size_t pos = 0;
    if (distinct) {
        target *targets = allocate(distinct, sizeof(*targets));
        plan.seeds = allocate(distinct, sizeof(*plan.seeds));
        size_t used = 0;
        for (size_t i = 0; i < items; ++i)
            if (counts[i])
                targets[used++] = (target){i, counts[i]};
        qsort(targets, distinct, sizeof(*targets), popular_first);
        used = 0;
        for (size_t t = 0; t < tiles; ++t) {
            size_t from = pos, first = used;
            for (size_t j = t; j < distinct; j += tiles) {
                uint64_t id = targets[j].id;
                plan.seeds[used++] = id;
                counts[id] = pos; // Repurpose counts as output cursors.
                pos += targets[j].users;
            }
            // An exceptionally popular target can be larger than a worker's
            // fair share. Split on batch boundaries, keeping its walk unique.
            size_t batches = 1 + (pos - from - 1) / CHUNK;
            size_t parts = batches > fair ? (workers < batches ? workers : batches) : 1;
            size_t slot = parts > 1 ? plan.shared++ : 0;
            for (size_t part = 0; part < parts; ++part) {
                size_t length = batches / parts + (part < batches % parts);
                size_t end = part + 1 == parts ? pos : from + length * CHUNK;
                plan.jobs[plan.count++] = (tile_job){
                    .from = from, .end = end, .seeds = {plan.seeds + first, used - first},
                    .part = part, .parts = parts, .slot = slot};
                from = end;
            }
        }
        free(targets);
    }
    for (size_t j = 0; j < fresh; ++j) {
        size_t from = pos + j * CHUNK;
        size_t end = users - from < CHUNK ? users : from + CHUNK;
        plan.jobs[plan.count++] = (tile_job){.from = from, .end = end, .parts = 1};
    }
    for (size_t u = 0; u < users; ++u) {
        size_t index = seed[u] == items ? pos++ : counts[seed[u]]++;
        plan.order[index] = u;
    }
    free(counts);
    free(seed);
    return plan;
}

void free_tiles(tile_plan *plan) {
    free(plan->seeds);
    free(plan->jobs);
    free(plan->order);
}
