#!/bin/bash
# b200.sh <slug> [slug...] | all — compile-only check for sm_100 (B200).
set -u
cd "$(dirname "$0")/.."
CUDA=/usr/local/cuda/bin/nvcc
BUILD=build
mkdir -p "$BUILD"

slugs=()
if [[ "${1:-}" == "all" ]]; then
    for f in harness/specs/*.cu; do slugs+=("$(basename "$f" .cu)"); done
else
    slugs=("$@")
fi

fail=0
for slug in "${slugs[@]}"; do
    spec="harness/specs/$slug.cu"
    sol="solutions/$slug/solution.cu"
    if [[ ! -f "$sol" ]]; then echo "== $slug: no solution"; fail=1; continue; fi
    if [[ ! -f "$spec" ]]; then echo "== $slug: no spec (skip)"; continue; fi
    if $CUDA -O2 -arch=sm_100 -std=c++17 -c "$sol" -o "$BUILD/b200_${slug}.o" 2> "$BUILD/b200_$slug.log"; then
        echo "== $slug: sm_100 OK"
    else
        echo "== $slug: sm_100 BUILD FAILED:"
        head -20 "$BUILD/b200_$slug.log"
        fail=1
    fi
done
exit $fail
