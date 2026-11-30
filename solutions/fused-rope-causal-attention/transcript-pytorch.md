# Fused RoPE Causal Attention — PyTorch (LeetGPU #153, hard)

Target: `python3 harness/test_phase2.py pytorch fused-rope-causal-attention`
Result: **PASS, all 10 cases** (fp64 torch-verified spec, tol 1e-5).

## Design

Rotate Q and K wholesale in fp64 (`cat([x0·c − x1·s, x1·c + x0·s])`
with the (S, half) tables broadcast over heads), then per head a full
(S, S) score matrix, −inf mask above the diagonal, row softmax, and
`ww @ V[g]`. Values never rotated; inputs never written.

## Notes

- The spec's reference initially used a per-(i, j) python rope_dot —
  correct but O(S²) python at S=4096 (the first harness run timed out
  at 590 s). Rewrote the reference vectorized (rope_all + per-head
  (S, S) matmul); same math, statement output identical.
- `_case` snapshots Q/K before solve (`_pre` list, popped in check())
  — the inputs-unmodified contract is enforced by comparison, and the
  pop-order discipline from #115 applies.
- Statement example verified: [[1, 0, 0, 0], [0.3775, 0.6225, 0, 0],
  [0.1863, 0.3072, 0.5065, 0]].
