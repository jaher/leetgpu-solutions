# Fused Gate-Up Projection with SiLU — Triton (LeetGPU #146, hard)

Target: `python3 harness/test_phase2.py triton fused-gate-up-silu`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-gate-up-silu.py`).

## Design

One program per (m, i): the gate dot (W column i) and the up dot
(W column I+i) walk H in the same 128-lane tiles — one x[m, tile]
read serves both fp64 accumulators. Epilogue in registers:
`o = g/(1+e^−g)·u` (SiLU·mul never touches HBM — the fused point).

## Notes

- W is (H, 2I) row-major; the two column loads differ by the I offset
  in the flat index `h*2I + i` vs `h*2I + I + i`.
- Scaled case (gate values to ±20): SiLU saturates smoothly; the fp64
  exp handles it without overflow.
- Statement example verified: diagonal 0.731059 (SiLU(1)), zeros
  elsewhere.
