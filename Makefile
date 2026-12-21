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

SPARSE = obj/src/diffusion/propagate.o obj/src/diffusion/simd.o
LIB = obj/src/sparse/model.o $(SPARSE) obj/src/diffusion/walk.o \
      obj/src/diffusion/batch.o obj/src/diffusion/tile.o \
      obj/src/optimization/fit.o obj/src/optimization/projection.o obj/src/optimization/hull.o
CLI = obj/cli/args.o obj/cli/cache.o obj/cli/input.o obj/cli/output.o obj/cli/run.o obj/cli/tiles.o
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

obj/fit_test: obj/tests/unit/fit.o obj/src/optimization/fit.o obj/src/optimization/projection.o obj/src/optimization/hull.o
obj/projection_test: obj/tests/unit/projection.o obj/src/optimization/projection.o
obj/indices_test: obj/tests/unit/indices.o $(SPARSE)
obj/tests/unit/partition.o: CPPFLAGS += -Ibenchmark
obj/partition_test: obj/tests/unit/partition.o obj/benchmark/partition.o libperdif.a
obj/simd_test: obj/tests/unit/simd.o obj/src/diffusion/simd.o
obj/hardware: obj/benchmark/hardware.o obj/benchmark/partition.o libperdif.a
obj/propagation: obj/benchmark/propagation.o libperdif.a
obj/api_test: obj/tests/unit/api.o libperdif.a
obj/quickstart: obj/examples/quickstart.o libperdif.a
obj/benchmark_run: obj/benchmark/benchmark.o libperdif.a
obj/tests/unit/active.o: CPPFLAGS += -Ibenchmark/solvers
obj/active_test: obj/tests/unit/active.o obj/benchmark/solvers/active.o
obj/hull_test: obj/tests/unit/hull.o obj/src/optimization/hull.o
obj/benchmark/compare.o obj/benchmark/solvers/main.o: CPPFLAGS += -Icli
perdif_compare: obj/benchmark/compare.o $(CLI) libperdif.a
perdif_solvers: obj/benchmark/solvers/main.o obj/benchmark/solvers/active.o $(CLI) libperdif.a
TESTS = obj/fit_test obj/projection_test obj/indices_test obj/simd_test obj/partition_test obj/api_test obj/active_test obj/hull_test
$(TESTS) obj/quickstart obj/benchmark_run obj/propagation obj/hardware perdif_compare perdif_solvers:
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test: all $(TESTS) obj/quickstart perdif_solvers perdif_compare obj/benchmark_run obj/propagation obj/hardware
	./obj/active_test
	./obj/hull_test
	./obj/fit_test
	./obj/projection_test
	./obj/indices_test
	./obj/simd_test
	./obj/partition_test
	./obj/api_test
	./obj/quickstart
	./obj/hardware 129 8 3 32
	./obj/propagation 128 8 3
	./obj/benchmark_run --traversal 128 8 17 3
	python3 tests/integration/test_cli.py
	python3 tests/integration/test_cache.py
	python3 tests/integration/test_solvers.py
	python3 tests/integration/test_hull_benchmark.py
	python3 tests/integration/test_systems.py
	python3 tests/integration/test_reuse.py
	python3 tests/integration/test_kernels.py
	python3 tests/integration/test_dispatch.py

test-yahoo: all
	OPENBLAS_NUM_THREADS=1 python3 tests/integration/test_yahoo.py

example: obj/quickstart
	./obj/quickstart

benchmark: obj/benchmark_run
	./obj/benchmark_run

clean:
	rm -f obj/src/*/*.[od] obj/cli/*.[od] obj/tests/unit/*.[od] obj/examples/*.[od] obj/benchmark/*.[od]
	rm -f $(TESTS) obj/quickstart obj/benchmark_run obj/propagation obj/hardware obj/benchmark/solvers/*.[od]
	rm -f libperdif.a $(PROGRAMS) perdif_compare perdif_solvers

-include $(wildcard obj/*/*.d obj/*/*/*.d)
