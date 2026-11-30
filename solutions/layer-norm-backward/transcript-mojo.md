# Layer Norm Backward — Mojo (LeetGPU #144, medium)

Target: `python3 harness/test_phase2.py mojo layer-norm-backward`
(= `mojo solutions/layer-norm-backward/layer_norm_backward.mojo`,
self-checked against an fp64 host reference). Result: **PASS, 6/6
self-check cases** (statement example, N=1, C=1, random, zero dy,
extremes ±250).

## Kernel layout

- `dx_kernel` — one thread per row (grid N, block 1): two serial
  C-passes (mg, mgx) then the dx store, fp64 throughout, saved
  mean/rstd read per row.
- `dgamma_kernel` / `dbeta_kernel` — thread per column, strided row
  loops with fp64 accumulators. dgamma recomputes xhat from the saved
  stats per (row, column); dbeta needs only dy.

## Notes

- Random cases compute mean/rstd on the host in fp64 then round to
  fp32 — exactly what a forward pass would have saved, so the device
  and reference read identical values.
- All device scalars Int32(...) at the enqueue; loop indices Int(...).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
layer-norm-backward --skip-cuda` →
`PASS layer-norm-backward (triton:PASS pytorch:PASS mojo:PASS)`.
