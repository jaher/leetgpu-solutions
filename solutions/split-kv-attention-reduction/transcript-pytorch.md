# Split-KV Attention Reduction — PyTorch (LeetGPU #128, medium)

Target: `python3 harness/test_phase2.py pytorch
split-kv-attention-reduction`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
m = lse.max(dim=0).values                       # (H,)
w = torch.exp(lse - m[None, :])
o = (w[:, :, None] * partial_out.double()).sum(dim=0)
output.copy_((o / w.sum(dim=0)[:, None]).float())
```

## Notes

- The max-subtraction is the whole numerical-stability requirement
  (lse can span hundreds).
- -inf lse rows give w = 0 exactly — empty splits drop out with no
  special-casing.
- Statement example verified.
