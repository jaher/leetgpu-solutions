# Mojo Transcript — LoRA Linear (LeetGPU #85, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate in both stages.

## Design

Two kernels, one thread per output element (grid (batch, rank) then
(batch, dout), block_dim=1):

1. `hidden_kernel`: thread (m, r) folds x[m,:]·A[r,:] over d_in →
   hidden (batch, rank) fp32.
2. `out_kernel`: thread (m, d) folds the base x·Wᵀ over d_in and the
   lora hidden·Bᵀ over rank in two fp64 accumulators, stores
   base + scale·lora.

Self-checks 5 shapes (rank=1 through 32×128×64 r=16) against an fp64
host reference at the harness 1e-3+1e-3 tolerance. The perf-size case
(256×4096×4096) is validated in the CUDA/spec2 paths; the fp64 host
reference is O(batch·dout·din) serial and stays moderate.

## Development

### Attempt 1: passed first try

The swiglu (#84) data-preparation lessons paid off directly: every
weight buffer got its own device allocation (no shared-buffer bug),
and all host slices/fills happen in a single forward pass before any
device copies (no fill-order bug). Kernel math is the standard
thread-per-element GEMM fold from matrix-multiplication and swiglu.

## Result

PASS all 5 self-check shapes. Files:
solutions/lora-linear/lora_linear.mojo, mojo.py. Verified with
harness/test_phase2.py mojo lora-linear and
tests/run_exercise.sh lora-linear.
