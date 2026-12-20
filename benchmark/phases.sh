#!/bin/sh
# Run from the repository root after building perdif_compare.
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
compare=${1:-./perdif_compare}
for trial in 1 2 3 4 5; do
    for strategy in free dictionary; do
        echo "trial=$trial workload=$strategy"
        "$compare" learn -strategy="$strategy" -max_walk=3
    done
    echo "trial=$trial workload=validation"
    "$compare" mselect -max_walk=10
done
