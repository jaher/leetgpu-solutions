# Block-Sparse KV Selection Attention — PyTorch (LeetGPU #119, hard)

Target: `python3 harness/test_phase2.py pytorch
block-sparse-kv-selection`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
kbar = zeros(H, nb, D).index_add_(1, blk, Kd) / cnt   # mean-pool
scores = einsum("hd,hbd->hb", Qd, kbar)               # unscaled
order = argsort(-scores, dim=1, stable=True)[:, :keep_n]  # ties -> low idx
# per head: gather the union of selected positions, softmax(K@Q/√D) @ V
```

`index_add_` + a position-count vector implements the tail-partial
mean (each position contributes to exactly one block; the count is
the block's real size).

## Notes

- `stable=True` argsort of −scores gives the tie rule for free.
- Statement example verified.
