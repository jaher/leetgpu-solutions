# Speculative Tree Attention — PyTorch (LeetGPU #132, hard)

Target: `python3 harness/test_phase2.py pytorch speculative-tree-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec,
`harness/specs2/speculative-tree-attention.py`).

## Design

Straight tensor form of the reference: per node i the ancestor chain
is walked on host (`p = int(parents[i]); while p >= 0`), then per head
the context columns and chain rows are concatenated
(`cat([Kcd[:, h], Ktd[chain, h]])`), scores = keys @ q / √D, stable
softmax, weighted V sum written into the (T, H, D) view of the output.

## Notes

- The chain walk and gather are tiny (chain ≤ T ≤ 128), so the
  host-side loop costs nothing against the softmax math.
- `Ktd[chain, h]` with a Python list index gathers rows directly — no
  bitmap machinery needed at this level.
- Statement example verified: [[1.6605, 1.3395], [1.4011, 1.5989],
  [2.0, 1.1978]].
- The Triton/Mojo OOB bug (unguarded threads corrupting later cases'
  parents tensors) never touched this path — pure torch ops, all
  accesses in-bounds.
