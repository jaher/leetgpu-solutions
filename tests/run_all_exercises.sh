#!/bin/bash
# tests/run_all_exercises.sh [slug...]
#
# Runs tests/run_exercise.sh over every solved exercise (every
# solutions/<slug>/ with a solution.cu), one line per exercise:
#   PASS <slug> (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
#   PASS <slug> (cuda-only)                     [no phase-2 files yet]
#   FAIL <slug> (...)
# Summary at the end; nonzero exit on any failure.
#
# Requires the phase-2 venv (torch) for exercises with phase-2 files —
# set P2ENV or run inside the container (see run_exercise.sh).
set -u
cd "$(dirname "$0")/.."

slugs=()
if [[ $# -gt 0 ]]; then
    slugs=("$@")
else
    for sol in solutions/*/solution.cu; do
        slugs+=("$(basename "$(dirname "$sol")")")
    done
fi

pass=0
fail=0
cuda_only=0
failed_names=()
for slug in "${slugs[@]}"; do
    out=$(bash tests/run_exercise.sh "$slug" 2>&1)
    rc=$?
    if [[ $rc -eq 0 ]]; then
        if [[ "$out" == *"cuda-only"* ]]; then
            cuda_only=$((cuda_only + 1))
        else
            pass=$((pass + 1))
        fi
        echo "$out"
    else
        fail=$((fail + 1))
        failed_names+=("$slug")
        echo "$out"
    fi
done

total=$((pass + fail + cuda_only))
echo "----------------------------------------"
echo "exercises: $pass full-pass, $cuda_only cuda-only, $fail failed, $total total"
if [[ $fail -gt 0 ]]; then
    echo "failed: ${failed_names[*]}"
    exit 1
fi
exit 0
