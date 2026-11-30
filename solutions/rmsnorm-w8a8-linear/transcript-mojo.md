# Fused RMSNorm and W8A8 Linear — Mojo (LeetGPU #149, hard)

Target: `python3 harness/test_phase2.py mojo rmsnorm-w8a8-linear`
(= `mojo solutions/rmsnorm-w8a8-linear/rmsnorm_w8a8_linear.mojo`,
self-checked against an fp64 host reference). Result: **PASS, 6/6
self-check cases** (statement example, M=1, K=1, zero row, 60×
outlier token, moderate 32/64/128).

## Kernel layout

- `quant_kernel` — thread per row: fp64 RMS + amax + quantize
  (round-half-away-from-zero via floor(+0.5)/ceil(−0.5) — within the
  statement's boundary-wiggle tolerance).
- `dot_kernel` — thread per (i, j): fp64 fold of the int products
  (exact below 2^53), dequant scale in fp64.

## Mojo 1.2 conventions applied

- floor/ceil need explicit `from std.math import` (not auto-imported).
- Int8 W loads widened via Float64(); Int32 q loads likewise.
- All device scalars Int32(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
rmsnorm-w8a8-linear --skip-cuda` →
`PASS rmsnorm-w8a8-linear (triton:PASS pytorch:PASS mojo:PASS)`.
