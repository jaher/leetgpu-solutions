# Mojo Transcript — SwiGLU MLP Block (LeetGPU #84, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate in both stages.

## Design

Two kernels, one thread per output element (grid (M, F) then (M, D),
block_dim=1):

1. `stage1_kernel`: thread (m, f) computes gate AND up (the shared x
   row is read once per thread), SiLU(gate)·up stored to h (M, F).
2. `stage2_kernel`: thread (m, d) folds h·W_down over F.

fp64 accumulation throughout; self-checks 5 shapes (statement-size,
1×1×1, odd 5×7×13, 8×16×24, 32×64×128) against an fp64 host reference
at the harness 2e-3+2e-3 tolerance. The perf-size chain is validated
in the CUDA/spec2 paths; the Mojo host reference is O(M·F·D) serial
fp64 and stays small.

## Development

### Attempt 1: wg/wu shared device buffer — wu read wg's memory

hw packs [wg | wu] (2·D·F); I passed the same device buffer for both
pointers, so wu read wg's half → 5×7×13 failed all cells. Fix: separate
dwg/dwu buffers; enqueue_copy has no dst_offset (memory rule), so the
wu half is sliced into its own host buffer first.

### Attempt 2: hwu slice copied BEFORE hw was filled

The slice loop was inserted above the fill loops during the attempt-1
patch, so hwu captured uninitialized memory (allocator-zeroed → h all
zeros → output cells 0/2 read as 0.0 while 1/3 coincidentally matched
— a misleading half-failure). A full replica program with dumps showed
all cells written correctly, isolating the difference to fill order.
Fix: move the slice after the fills.

### Lesson

Host-buffer preparation order is part of correctness: any derived
slice (wu = hw[DF:]) must come after its source is populated. When a
failure pattern looks impossible (some cells match, some zero),
replicate the whole run_case in a standalone program with dumps —
the replica's clean run pinpoints ordering/state differences the
kernel can't cause.

## Result

PASS all 5 self-check shapes. Files:
solutions/swiglu-mlp-block/swiglu_mlp_block.mojo, mojo.py. Verified
with harness/test_phase2.py mojo swiglu-mlp-block and
tests/run_exercise.sh swiglu-mlp-block.
