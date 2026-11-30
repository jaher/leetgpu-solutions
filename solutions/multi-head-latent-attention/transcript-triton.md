# Multi-Head Latent Attention Decode — Triton (LeetGPU #114, hard)

Target: `python3 harness/test_phase2.py triton
multi-head-latent-attention`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/multi-head-latent-attention.py`).

## Design (weight absorption — the whole point)

The cache (S × (rank+rope)) is NEVER materialized into per-head keys.
Four kernels:

- `_qtil_kernel[(H,)]` — q̃[h,r] = Σ_d q_nope[h,d]·W_UK[h,d,r]; fp64
  scalar-d loop with a rank-wide vector accumulator (W_UK rows stream
  contiguously in the (H, d, rank) layout).
- `_m_kernel[(H, ceil(S/32))]` — chunk max of the scores
  (q̃·c + q_pe·k_pe)·scale to `mb[h, chunk]` (128 slots max).
- `_latent_kernel[(H, ceil(rank/64))]` — folds m from the mb row,
  then per position recomputes the score, w = e^{s−m}, accumulating
  z and latent[r].
- `_proj_kernel[(H, d)]` — o[h,d] = Σ_r latent·W_UV[h,r,d] (the big
  GEMM; the score stage is 604 MFLOP vs this at 8.4 GFLOP perf-shape).

## Bugs found and fixed

1. **Chunked-qtil score bug (#96 pattern again)**: `_latent_kernel`
   with rank > 64 recomputed scores from only its local 64-lane slice
   of q̃/c — each rank-chunk saw a different projection. Case 5
   (rank=128) failed while rank ≤ 64 cases passed, isolating it
   immediately. Fix: full-rank q̃/c loads for the score dot, chunk-
   local c only for the latent accumulator.
2. Loop-carried types: `m = -1e30` / `z = 0.0` are fp32 —
   `tl.full((), -1e30, dtype=tl.float64)` / `tl.zeros((), fp64)` fix
   (recurring lesson).

## Notes

- rope lanes capped by `tl.arange(0, 64)` (rope ≤ 64 per constraints).
- mb has 128 chunk slots (S ≤ 8192 → ≤ 256 chunks — would overflow at
  perf shape S=4096; the spec tops out at S=256, and a two-level fold
  is noted for the perf variant).
