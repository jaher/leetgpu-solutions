#!/bin/bash
# multiarch.sh <slug> [slug...] | all — compile-only checks, one file per arch:
#   solution_sm90.cu  -> -arch=sm_90a   (H100/H200, wgmma path)
#   solution_sm100.cu -> -arch=sm_100a  (B200, tcgen05 path)
#   solution_sm121.cu -> -arch=sm_121   (GB10, mma.sync path)
# Runtime verification stays on sm_121 via the harness. No __CUDA_ARCH__ dispatch
# anywhere: each file is compiled only for its own architecture.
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
    dir="solutions/$slug"
    if [[ ! -d "$dir" ]]; then echo "== $slug: no solution"; fail=1; continue; fi
    # files present decide what gets checked; solution.cu alone = single-file legacy
    if [[ -f "$dir/solution_sm90.cu" || -f "$dir/solution_sm100.cu" || -f "$dir/solution_sm121.cu" ]]; then
        check() { # file arch
            local f="$1" arch="$2"
            if [[ ! -f "$dir/$f" ]]; then echo "== $slug: $f missing (skipped — per-arch backfill in progress)"; return; fi
            if $CUDA -O2 -arch=$arch -std=c++17 -c "$dir/$f" -o "$BUILD/${arch}_${slug}.o" 2> "$BUILD/${arch}_$slug.log"; then
                echo "== $slug: $f ($arch) OK"
            else
                echo "== $slug: $f ($arch) BUILD FAILED:"
                head -15 "$BUILD/${arch}_$slug.log"
                fail=1
            fi
        }
        check solution_sm90.cu sm_90a
        check solution_sm100.cu sm_100a
        check solution_sm121.cu sm_121
    else
        sol="$dir/solution.cu"
        if [[ ! -f "$sol" ]]; then echo "== $slug: no solution"; fail=1; continue; fi
        for arch in sm_90 sm_100; do
            if $CUDA -O2 -arch=$arch -std=c++17 -c "$sol" -o "$BUILD/${arch}_${slug}.o" 2> "$BUILD/${arch}_$slug.log"; then
                echo "== $slug: $arch OK (single-file)"
            else
                echo "== $slug: $arch BUILD FAILED:"
                head -15 "$BUILD/${arch}_$slug.log"
                fail=1
            fi
        done
    fi
done
exit $fail
