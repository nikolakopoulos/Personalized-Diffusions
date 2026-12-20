# Standalone build for existing experiments. Use CMake for installation.
CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra
CPPFLAGS += -Iinclude -Isrc -D_POSIX_C_SOURCE=200809L
ifeq ($(PERDIF_DISABLE_SIMD),1)
CPPFLAGS += -DPERDIF_DISABLE_SIMD
endif
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -D_DARWIN_C_SOURCE -DACCELERATE_NEW_LAPACK
BLAS_LIBS ?= -framework Accelerate
else
BLAS_LIBS ?= -lopenblas
endif
LDLIBS += $(BLAS_LIBS) -lm -pthread

LIB = obj/src/sparse/model.o obj/src/diffusion/walk.o obj/src/diffusion/batch.o \
      obj/src/optimization/fit.o obj/src/optimization/projection.o
CLI = obj/cli/args.o obj/cli/cache.o obj/cli/input.o obj/cli/output.o obj/cli/run.o
PROGRAMS = perdif_learn perdif_mselect
.PHONY: all clean test test-yahoo example benchmark
all: $(PROGRAMS)

libperdif.a: $(LIB)
	$(AR) rcs $@ $^

$(PROGRAMS): perdif_%: obj/cli/%.o $(CLI) libperdif.a
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

obj/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -pthread -MMD -MP -c $< -o $@

obj/fit_test: obj/tests/unit/fit.o obj/src/optimization/fit.o obj/src/optimization/projection.o
obj/projection_test: obj/tests/unit/projection.o obj/src/optimization/projection.o
obj/api_test: obj/tests/unit/api.o libperdif.a
obj/quickstart: obj/examples/quickstart.o libperdif.a
obj/benchmark_run: obj/benchmark/benchmark.o libperdif.a
obj/benchmark/compare.o: CPPFLAGS += -Icli
perdif_compare: obj/benchmark/compare.o $(CLI) libperdif.a
obj/fit_test obj/projection_test obj/api_test obj/quickstart obj/benchmark_run perdif_compare:
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test: all obj/fit_test obj/projection_test obj/api_test obj/quickstart
	./obj/fit_test
	./obj/projection_test
	./obj/api_test
	./obj/quickstart
	python3 tests/integration/test_cli.py
	python3 tests/integration/test_cache.py

test-yahoo: all
	OPENBLAS_NUM_THREADS=1 python3 tests/integration/test_yahoo.py

example: obj/quickstart
	./obj/quickstart

benchmark: obj/benchmark_run
	./obj/benchmark_run

clean:
	rm -f obj/src/*/*.[od] obj/cli/*.[od] obj/tests/unit/*.[od] obj/examples/*.[od] obj/benchmark/*.[od]
	rm -f obj/fit_test obj/projection_test obj/api_test obj/quickstart obj/benchmark_run
	rm -f libperdif.a $(PROGRAMS) perdif_compare

-include $(wildcard obj/*/*.d obj/*/*/*.d)
