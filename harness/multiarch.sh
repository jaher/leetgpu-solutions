#!/bin/bash
# multiarch.sh <slug> [slug...] | all — compile-only checks for sm_90 (H100/H200)
# and sm_100 (B200). Runtime verification stays on sm_121 (GB10).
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
    sol="solutions/$slug/solution.cu"
    if [[ ! -f "$sol" ]]; then echo "== $slug: no solution"; fail=1; continue; fi
    for arch in sm_90 sm_100; do
        if $CUDA -O2 -arch=$arch -std=c++17 -c "$sol" -o "$BUILD/${arch}_${slug}.o" 2> "$BUILD/${arch}_$slug.log"; then
            echo "== $slug: $arch OK"
        else
            echo "== $slug: $arch BUILD FAILED:"
            head -15 "$BUILD/${arch}_$slug.log"
            fail=1
        fi
    done
done
exit $fail
