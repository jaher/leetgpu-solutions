# Fused LayerNorm Linear GELU — Triton (LeetGPU #131, medium)

Target: `python3 harness/test_phase2.py triton
fused-layernorm-linear-gelu`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/fused-layernorm-linear-gelu.py`).

## Design

Three kernels (the "fused" epilogue split for correctness-first):

- `_stats_kernel[(M,)]` — fp64 mean + biased var per row (two passes
  over K in 1024-tiles), rstd stored.
- `_gemm_kernel` — (BT=16, BN=64) tiles, K-chunks of 64: xhat
  recomputed on the fly from x/mu/rstd (+gamma, +beta), `tl.dot`
  fp64 into h (no normalized-activation writeback).
- `_epilogue_kernel` — h += bias[n] (indexed `p % N`), exact erf
  GELU: `h/2·(1 + erf(h/√2))`.

## Bug found and fixed

- **Masked-lane variance pollution**: the var fold loaded with
  `other=0.0` and accumulated `(xv − mu)²` over ALL 1024 lanes —
  masked lanes contributed mu² each, inflating var by ~1022·mu²/K.
  The statement case (row 0: mu=2) gave rstd ≈ 0.022 instead of ≈ 1.
  Fix: `df = where(km, xv − mu, 0.0)` before the square. (The mean
  fold was safe only because mu of the padded zeros cancels in the
  sum — the var fold does not.)

## Notes

- erf available as `tl.math.erf`; the √2 constant folded to
  0.7071067811865476.
- Large-offset case (−1000): the two-pass mean/var handles the
  cancellation in fp64.
