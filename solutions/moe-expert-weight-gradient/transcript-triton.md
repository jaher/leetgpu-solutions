# MoE Expert Weight Gradient — Triton (LeetGPU #155, medium)

Target: `python3 harness/test_phase2.py triton
moe-expert-weight-gradient`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec,
`harness/specs2/moe-expert-weight-gradient.py`).

## Design

`_dw_kernel[(G, ceil(K/64), ceil(N/64))]` — one program per (expert,
(k, n)-tile): loads the group boundaries from group_offsets, loops the
group's rows in 32-chunks, `acc += tl.dot(trans(X-tile), dY-tile)` in
fp64, stores the K×N tile. The wrapper zero-fills dW first — empty
groups keep their zeros and every element is written.

## Notes

- The ragged dimension is the REDUCTION dim here (unlike the forward
  grouped GEMM where it's M) — the loop bound is per-group e−s.
- `mm = (mv < e − s) & (e > s)` guards the row loop for empty groups
  (range(0, 0, 32) is naturally empty too).
- Statement example verified: dW[0] = [[7, 3], [0, −1]], dW[1] = 0
  (empty), dW[2] = [[0, 0], [−4, 12]].
