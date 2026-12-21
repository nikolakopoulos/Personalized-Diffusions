// Forced include for the isolated fault test only. Declare the real C and
// POSIX interfaces before redirecting calls in the tested translation units.
#ifndef PD_FAULT_INJECT_H
#define PD_FAULT_INJECT_H

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

void *test_calloc(size_t count, size_t bytes);
void *test_malloc(size_t bytes);
void *test_realloc(void *ptr, size_t bytes);
void test_free(void *ptr);
FILE *test_fdopen(int fd, const char *mode);
size_t test_fread(void *ptr, size_t bytes, size_t count, FILE *file);
size_t test_fwrite(const void *ptr, size_t bytes, size_t count, FILE *file);
int test_thread(pthread_t *thread, const pthread_attr_t *attr, void *(*task)(void *), void *arg);

#define calloc test_calloc
#define malloc test_malloc
#define realloc test_realloc
#define free test_free
#define fdopen test_fdopen
#define fread test_fread
#define fwrite test_fwrite
#define pthread_create test_thread

#endif
