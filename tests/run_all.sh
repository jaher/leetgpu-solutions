#!/bin/bash
# tests/run_all.sh [slug...] | quick
#
# Single test runner for the solved problems. For each problem:
#   1. builds + runs tests/edge_specs/<slug>.cu — an edge spec that
#      (a) re-runs the harness's own cases as a regression guard and
#      (b) applies additional edge cases (tiny/odd sizes, boundary
#      values, dtype extremes),
#   2. reports PASS/FAIL per problem with a summary.
#
# The existing harness checks (harness/test.sh) remain the source of
# truth for the PASS bar; this suite is additional coverage on top.
#
# "quick" runs only the problems with bespoke edge bodies (fast smoke).

set -u
cd "$(dirname "$0")/.."

ARCH=sm_121
CUDA=/usr/local/cuda/bin/nvcc
BUILD=build/tests
mkdir -p "$BUILD"

if [[ "${1:-}" == "quick" ]]; then
    # problems with bespoke edge bodies (grow as coverage is extended)
    slugs=(relu vector-addition)
else
    slugs=()
    if [[ "${1:-}" == "all" || $# -eq 0 ]]; then
        for f in tests/edge_specs/*.cu; do
            slugs+=("$(basename "$f" .cu)")
        done
    else
        slugs=("$@")
    fi
fi

pass=0
fail=0
failed_names=()
for slug in "${slugs[@]}"; do
    edge="tests/edge_specs/$slug.cu"
    sol="solutions/$slug/solution.cu"
    if [[ ! -f "$sol" ]]; then
        echo "SKIP $slug (no solution)"
        continue
    fi
    if [[ ! -f "$edge" ]]; then
        echo "SKIP $slug (no edge spec)"
        continue
    fi
    bin="$BUILD/$slug"
    if $CUDA -O2 -arch=$ARCH -std=c++17 -Xcompiler -Wall \
        "$sol" "$edge" harness/util.cu harness/main.cu \
        -o "$bin" > "$BUILD/$slug.log" 2>&1; then
        if out=$("$bin" 2>&1); then
            echo "PASS $slug"
            pass=$((pass + 1))
        else
            echo "FAIL $slug"
            echo "$out" | sed 's/^/    /'
            fail=$((fail + 1))
            failed_names+=("$slug")
        fi
    else
        echo "FAIL $slug (build)"
        tail -5 "$BUILD/$slug.log" | sed 's/^/    /'
        fail=$((fail + 1))
        failed_names+=("$slug")
    fi
done

echo "----------------------------------------"
echo "tests: $pass passed, $fail failed, $((pass + fail)) total"
if [[ $fail -gt 0 ]]; then
    echo "failed: ${failed_names[*]}"
    exit 1
fi
exit 0
