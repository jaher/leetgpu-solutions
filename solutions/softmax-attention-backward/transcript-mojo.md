# Mojo Transcript — Softmax Attention Backward (LeetGPU #111)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same materialized-intermediate design: P rowwise (thread
per row, two sweeps — exp into the p buffer then renormalize, no
extra scratch), dP/D/dS thread-per-element, then three
thread-per-element GEMM folds in fp64.

## Design

Seven kernels mirroring the Triton pipeline. The fp64 host reference
materializes P, dP, D serially FIRST, then computes all three
gradients from them — the first draft tangled per-row D recomputation
into the dK/dV loops and was discarded (globals are illegal in Mojo
1.2, so helper-store tricks are off the table; local arrays in
run_case keep everything in scope). Self-checks 5 shapes (1×1×1, the
statement example 2×3×4, 16×16×8, 30×15×7, 100×255×50) at 1e-4.

## Development

### Attempt 1: leftover dO→dp copy with mismatched sizes

A scratch `dpb` buffer (M·N) received `enqueue_copy(dst=dpb, src=hdo)`
where hdo is M·d — "not enough data in src" at the third case. The
buffer was unused (dob is the real dO); removed.

### Attempt 2: PASS

All 5 self-check shapes pass.

### Lesson

When the host reference needs materialized intermediates (P, dP, D),
allocate them as separate fp64 host buffers up front and fill in
dedicated passes — recomputing D inside consumer loops tripled the
code and produced a tangle worth discarding outright (the third
rewrite of run_case in this series; the "discard and rewrite cleanly"
rule from fused-rms #83 applies to host code too).

## Result

PASS all 5 self-check shapes. Files:
solutions/softmax-attention-backward/softmax_attention_backward.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
softmax-attention-backward and tests/run_exercise.sh
softmax-attention-backward.
