#!/bin/bash
# tests/run_exercise.sh <slug> [--skip-cuda]
#
# Per-exercise end-to-end verification: ONE command proves an exercise
# across every language it is implemented in.
#
#   1. CUDA bar (source of truth): harness/test.sh <slug> — builds
#      solution_sm121.cu against harness/specs/<slug>.cu and checks
#      against the CPU reference on the GB10.
#   2. Phase-2 languages: harness/test_phase2.py <lang> <slug> for each
#      of triton / pytorch / mojo — only for languages with a solution
#      file present. Problems without phase-2 files yet report "cuda-only".
#
# The phase-2 venv (torch/triton inside /tmp/p2env) is REQUIRED for the
# language checks. The runner picks it via $P2ENV, then /tmp/p2env/bin/
# python, and FAILS LOUDLY if neither has torch — it never silently
# reports PASS with a missing stack. (On the DGX host, run this inside
# the claude-leetgpu container where /tmp/p2env lives.)
#
# Exit 0 = the exercise fully passes in every implemented language.
set -u
cd "$(dirname "$0")/.."

slug="${1:-}"
skip_cuda="${2:-}"
if [[ -z "$slug" ]]; then
    echo "usage: tests/run_exercise.sh <slug> [--skip-cuda]"
    exit 2
fi

fail=0
declare -a langs=()
declare -a results=()

# --- CUDA bar ---
if [[ "$skip_cuda" != "--skip-cuda" ]]; then
    if bash harness/test.sh "$slug" > /tmp/ex_${slug}_cuda.log 2>&1; then
        langs+=("cuda"); results+=("PASS")
    else
        langs+=("cuda"); results+=("FAIL")
        fail=1
        echo "CUDA bar failed for $slug:" >&2
        tail -20 /tmp/ex_${slug}_cuda.log >&2
    fi
fi

# --- Phase-2 venv discovery (must exist and import torch) ---
P2PY="${P2ENV:-/tmp/p2env/bin/python}"
if [[ ! -x "$P2PY" ]]; then
    P2PY="$(command -v python3 || true)"
fi
if [[ ! -x "$P2PY" ]] || ! "$P2PY" -c "import torch" >/dev/null 2>&1; then
    if ls solutions/$slug/triton.py solutions/$slug/pytorch.py solutions/$slug/mojo.py >/dev/null 2>&1; then
        echo "FAIL $slug (phase-2 venv missing: no python with torch found;"
        echo "     set P2ENV=<path-to-python> or run inside the container)"
        exit 1
    fi
    # CUDA-only exercise: no phase-2 files to check
    if [[ "$skip_cuda" == "--skip-cuda" ]]; then
        echo "usage error: --skip-cuda with no phase-2 files"
        exit 2
    fi
    echo "PASS $slug (cuda-only)"
    exit 0
fi

# --- Phase-2 languages (only those with solution files) ---
have_any=0
for lang in triton pytorch mojo; do
    if [[ -f "solutions/$slug/$lang.py" ]]; then
        have_any=1
        if "$P2PY" harness/test_phase2.py "$lang" "$slug" > /tmp/ex_${slug}_${lang}.log 2>&1; then
            langs+=("$lang"); results+=("PASS")
        else
            langs+=("$lang"); results+=("FAIL")
            fail=1
            echo "$lang failed for $slug:" >&2
            tail -20 /tmp/ex_${slug}_${lang}.log >&2
        fi
    fi
done

if [[ $have_any -eq 0 && "$skip_cuda" != "--skip-cuda" ]]; then
    echo "PASS $slug (cuda-only)"
    exit 0
fi

# --- Report ---
verdict="PASS"
if [[ $fail -ne 0 ]]; then
    verdict="FAIL"
fi
summary=""
for i in "${!langs[@]}"; do
    summary+="${langs[$i]}:${results[$i]} "
done
echo "$verdict $slug ($summary)"
exit $fail
