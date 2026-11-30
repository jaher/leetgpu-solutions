# Mojo Transcript — Fused Residual Add + RMS Norm (LeetGPU #83, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics, fp32 in/out, fp64 accumulation for the
sum-of-squares.

## Design

Three kernels, one block of 256 lanes per row (grid (N,), the
block-chunked reduction template from mean-squared-error #21):

1. `s2_kernel`: grid-strided over C per lane; each lane writes its fp32
   partial Σz² to part[row·256 + lane] (one owner per slot).
2. `fold_kernel`: lane 0 serially folds the row's 256 partials (256
   adds — cheaper than a host round-trip) into
   inv = 1/sqrt(s2/C + eps), stored per-row.
3. `scale_kernel`: grid-strided re-add of x+r, scale by inv·w, store.

No inter-block races: every scratch slot has exactly one owner lane
(the only-owner-writes rule), and kernel boundaries synchronize the
partials/inv scratch.

## Development

### Attempt 1: skeleton with mixed-up scratch pointers — discarded

The first draft tried to fold the per-lane partials inside the same
kernel via lane-0 serial reads with half-formed pointer arithmetic
(a placeholder `o.unsafe_offset(0)[] = ...` line even survived into
the file). Discarded rather than patched: the established three-kernel
partials template (s2 → fold → scale) maps onto this problem exactly.
Rewritten cleanly, passed first try.

### Lesson

When a new problem matches an established template within ~10 lines of
variation, don't inline the fold into the producer kernel to "save a
launch" — the template's kernel boundaries are what make the
no-atomics design race-free.

## Result

PASS all 6 self-check shapes. Files:
solutions/fused-residual-add-rms-norm/fused_residual_add_rms_norm.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
fused-residual-add-rms-norm and tests/run_exercise.sh
fused-residual-add-rms-norm.
