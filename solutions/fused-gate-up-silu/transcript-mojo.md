# Fused Gate-Up Projection with SiLU — Mojo (LeetGPU #146, hard)

Target: `python3 harness/test_phase2.py mojo fused-gate-up-silu`
(= `mojo solutions/fused-gate-up-silu/fused_gate_up_silu.mojo`,
self-checked against an fp64 host reference). Result: **PASS, 6/6
self-check cases** (statement example, M=1, H=1, I=1, scaled ±20,
moderate 32/128/256).

## Kernel layout

`gateup_kernel` — thread per (m, i), fp64 dots over H for both the
gate and up columns (W (H, 2I) row-major: flat offsets `h*2I + i`
and `h*2I + I + i`), SiLU·mul epilogue in registers, fp32 store.

## Mojo 1.2 conventions applied

- Float32 * Float64 SIMD multiply is rejected ("the SIMD type must be
  floating point" — the float32 operand makes the whole expression
  fp32 SIMD); the scaled-weight generator computes in Float64 then
  casts once.
- exp on Float64 fine; thread-per-element with the flat guard
  `t < M*I`.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-gate-up-silu --skip-cuda` →
`PASS fused-gate-up-silu (triton:PASS pytorch:PASS mojo:PASS)`.
