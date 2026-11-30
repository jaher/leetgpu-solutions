# Multi-Scale Deformable Attention — Triton (LeetGPU #123, hard)

Target: `python3 harness/test_phase2.py triton
multi-scale-deformable-attention`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec,
`harness/specs2/multi-scale-deformable-attention.py`).

## Design

`_msda_kernel[(Q, H)]` — one program per (query, head) with a
D-lane (≤ 64) fp64 accumulator; loops (level, point) pairs and the 4
bilinear corners:

- Level geometry from device tables: `shapes[l] = (Hl, Wl)` and the
  host-computed exclusive prefix sum `starts[l]`.
- Half-pixel mapping `x = loc_x·Wl − 0.5`, floor, dx/dy; corner
  weights `wy·wx` (i/j selects the +0 offset).
- Zero padding: corners outside the grid are loaded with
  `mask=dm & ok, other=0` after clamping the index (no OOB, no branch).
- Attention weights used exactly as given (no renormalization).

## Notes

- The float→int index math stays in fp64 (r/c compared as floats,
  clamped, then `.to(tl.int64)` for the flat gather) — no
  int/float conversion pitfalls.
- Statement example verified: [6.25, 3.25] (center-of-level-0 average
  2.5 + level-1 pixel 10; the out-of-grid corners of query 1's
  (1.0, 1.0) sample contribute zero, leaving 0.25·4).
