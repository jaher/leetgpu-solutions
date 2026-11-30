# Block-Sparse KV Selection Attention — Triton (LeetGPU #119, hard)

Target: `python3 harness/test_phase2.py triton
block-sparse-kv-selection`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec,
`harness/specs2/block-sparse-kv-selection.py`).

## Design

Three kernels:

- `_pool_kernel[(H, nb)]` — kbar[h, b] = mean of K over the block
  (tail partial averages existing positions: hi clamped to S, count
  hi−lo).
- `_sel_kernel[(H,)]` — scores = Q·kbar (UNSCALED); the stable top-k
  rank rule selects in place: block b kept iff
  `#{b': sc' > sc_b} + #{b' < b : sc' == sc_b} < keep_n` — a vector
  compare over the 256-block budget, no argsort materialized. This
  gives deterministic ties toward the smaller index.
- `_attn_kernel[(H,)]` — two passes over all S positions; each
  position tests its block's selection bit `sel[h, t//bs]`; softmax
  with scale 1/√D over the union.

## Notes

- keep_n = min(ns, nb); ns ≥ nb degenerates to dense attention.
- The score is the unscaled dot (the softmax inside attention uses
  the scaled one — two different formulas in the same problem).
- Statement example verified: head 0 keeps block 0 → [2, 3]; head 1
  keeps block 1 → [6, 7].
