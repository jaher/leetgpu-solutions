# Fused AdamW — Mojo (LeetGPU #127, medium)

Target: `python3 harness/test_phase2.py mojo fused-adamw`
(= `mojo solutions/fused-adamw/fused_adamw.mojo`, self-checked
against an fp64 host reference). Result: **PASS, 7/7 self-check
cases** (both statement examples, random t=5, wd=1, zero betas,
eps=1e-2, prefilled moments t=100000).

## Kernel layout

`adamw_kernel` — thread per element, fp64 chain, three in-place
stores (params/m/v). The bias-correction powers are computed on the
host (`1 − β^t` via Mojo's `**` on Float64) and passed as Float64
kernel args.

## Mojo 1.2 conventions applied

- Float64 kernel args need Float64(...) at the enqueue call site
  (the #114 DevicePassable lesson).
- `pow` imported from std.math but `**` works on Float64 scalars;
  sqrt for the second-moment root.
- All in-place stores with no scratch — the fused single-pass design.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-adamw --skip-cuda` →
`PASS fused-adamw (triton:PASS pytorch:PASS mojo:PASS)`.
