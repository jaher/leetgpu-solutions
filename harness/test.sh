#!/bin/bash
# test.sh <slug> [slug...] | all
# Builds and runs the harness for each problem slug.
set -u
cd "$(dirname "$0")/.."

ARCH=sm_121
CUDA=/usr/local/cuda/bin/nvcc
BUILD=build
mkdir -p "$BUILD"

slugs=()
if [[ "${1:-}" == "all" ]]; then
    for f in harness/specs/*.cu; do
        b=$(basename "$f" .cu)
        slugs+=("$b")
    done
else
    slugs=("$@")
fi

fail=0
for slug in "${slugs[@]}"; do
    spec="harness/specs/$slug.cu"
    sol="solutions/$slug/solution.cu"
    # one-file-per-arch layout: GB10 runtime file is solution_sm121.cu
    if [[ -f "solutions/$slug/solution_sm121.cu" ]]; then
        sol="solutions/$slug/solution_sm121.cu"
    fi
    if [[ ! -f "$spec" ]]; then echo "== $slug: no spec (skipping)"; continue; fi
    if [[ ! -f "$sol" ]]; then echo "== $slug: no solution yet"; fail=1; continue; fi
    echo "== $slug"
    if ! $CUDA -O2 -arch=$ARCH -std=c++17 -Xcompiler -Wall \
        "solutions/$slug/solution.cu" "$spec" harness/util.cu harness/main.cu \
        -o "$BUILD/test_$slug" 2> "$BUILD/test_$slug.log"; then
        echo "   BUILD FAILED:"
        cat "$BUILD/test_$slug.log"
        fail=1
        continue
    fi
    if ! "$BUILD/test_$slug"; then
        fail=1
    fi
done
exit $fail
