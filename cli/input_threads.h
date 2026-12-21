#ifndef PERDIF_INPUT_THREADS_H
#define PERDIF_INPUT_THREADS_H

#include <pthread.h>
#include <stdio.h>

#include "cli.h"

// Input parallelism is optional. If the system cannot supply a helper, the
// caller performs both tasks. The task and its result live through the join.
static inline bool start_input_thread(pthread_t *thread, void *(*task)(void *), void *arg) {
    int err = pthread_create(thread, NULL, task, arg);
    if (err)
        fprintf(stderr, "Cannot start input thread (error %d), continuing serially\n", err);
    return !err;
}

static inline void join_input_thread(pthread_t thread) {
    int err = pthread_join(thread, NULL);
    if (err)
        fail("Cannot join input thread (error %d)", err);
}

#endif
