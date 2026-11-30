# Differential Attention — Triton (LeetGPU #148, hard)

Target: `python3 harness/test_phase2.py triton differential-attention`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/differential-attention.py`).

## Design

Thread per (head, query row), 4 passes over the causal key range
(t ≤ i), fp64:

1. m1, m2 — separate row maxes of the two map scores (the two
   softmaxes are INDEPENDENT, each with its own shift).
2. z1, z2 — the two denominators.
3. sumsq of O over all 2d features (feature chunks of 128; scores
   recomputed per chunk — the #96 redundancy pattern).
4. normalized store: (1−λinit)·O/√(sumsq/2d + 1e-5).

The V row is the FULL 2d width (O[i] spans 2d features).

## Notes

- `d.to(tl.float64)` fails ('int' object has no attribute 'to' — d is
  a runtime int arg); use `tl.full((), d, dtype=tl.float64)`.
- λ = 0 (single map) and λ = 1 (pure difference) both work; the
  all-zero-O case (V = 0) gives exactly 0/√1e-5 = 0.
- Statement example verified: [1.1314, 0], [0.0445, 1.1305].
