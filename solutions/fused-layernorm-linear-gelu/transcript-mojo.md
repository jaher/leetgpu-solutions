# Fused LayerNorm Linear GELU — Mojo (LeetGPU #131, medium)

Target: `python3 harness/test_phase2.py mojo
fused-layernorm-linear-gelu`
(= `mojo solutions/fused-layernorm-linear-gelu/
fused_layernorm_linear_gelu.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 6/6 self-check cases** (statement
example, M=1, K=1, N=1, offset −1000, moderate 32/128/128).

## Kernel layout

- `stats_kernel` — thread per row: fp64 mean/var passes (the masked-
  lane pollution bug from the Triton version can't happen here —
  scalar folds walk exactly K elements).
- `gemm_kernel` — thread per (m, n): xhat recomputed per k from the
  saved stats, fp64 dot, + nothing (bias in the epilogue).
- `gelu_kernel` — elementwise: h += bias[p % N], then
  `h/2·(1 + erf(h·0.7071))`. erf from std.math is fp64-capable.

## Notes

- The offset-generator multiply: `Float32(fp64_expr) * 3.0` — keep
  the whole expression in Float64 before a single cast (the #146
  Float32*Float64 SIMD lesson).
- Statement example verified.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-layernorm-linear-gelu --skip-cuda` →
`PASS fused-layernorm-linear-gelu (triton:PASS pytorch:PASS
mojo:PASS)`.
