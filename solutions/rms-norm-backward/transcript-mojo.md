# RMS Norm Backward — Mojo (LeetGPU #142, medium)

Target: `python3 harness/test_phase2.py mojo rms-norm-backward`
(= `mojo solutions/rms-norm-backward/rms_norm_backward.mojo`,
self-checked against an fp64 host reference). Result: **PASS, 7/7
self-check cases** (statement example, N=1, C=1, zero dy, zero x,
extremes ±250, moderate N=64/C=256).

## Kernel layout

- `dx_kernel` — one thread per row (grid N, block 1): serial C-passes
  in fp64 — mean-square → r, dot = Σ g·xhat, dx store. No scratch.
- `dw_kernel` — thread per column: strided row loop with the row
  stat recomputed per (row, column) pair — O(N·C²) worst case but
  deterministic and correct; fine for the self-check shapes.

## Notes

- sqrt on Float64 from std.math works (fp64 exp/sqrt supported;
  cos/sin are fp32-only — the #93 lesson).
- Every output element written (grid covers N rows / C columns
  exactly, guards test the decoded count).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
rms-norm-backward --skip-cuda` →
`PASS rms-norm-backward (triton:PASS pytorch:PASS mojo:PASS)`.
