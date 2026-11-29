#!/bin/bash
# perf.sh <slug> — build and run the perf benchmark for one problem.
# Each solution dir may provide bench.cu (variant benchmark); if absent,
# times the harness path once as a baseline.
set -u
cd "$(dirname "$0")/.."
ARCH=sm_121
CUDA=/usr/local/cuda/bin/nvcc
BUILD=build
mkdir -p "$BUILD"
slug="$1"

if [[ -f "solutions/$slug/bench.cu" ]]; then
    echo "== $slug (benchmark)"
    # bench.cu declares extern solve; link the solution translation unit (same
    # file selection as test.sh: solution_sm121.cu when present, else solution.cu)
    sol="solutions/$slug/solution.cu"
    if [[ -f "solutions/$slug/solution_sm121.cu" ]]; then
        sol="solutions/$slug/solution_sm121.cu"
    fi
    if ! $CUDA -O3 -arch=$ARCH -std=c++17 -Xptxas -O3 \
        "solutions/$slug/bench.cu" "$sol" harness/util.cu \
        -o "$BUILD/bench_$slug" 2> "$BUILD/bench_$slug.log"; then
        echo "BENCH BUILD FAILED:"; cat "$BUILD/bench_$slug.log"; exit 1
    fi
    "$BUILD/bench_$slug"
else
    echo "== $slug (no bench.cu; baseline timing not available)"
fi
