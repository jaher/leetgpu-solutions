# MoE Expert Weight Gradient — PyTorch (LeetGPU #155, medium)

Target: `python3 harness/test_phase2.py pytorch
moe-expert-weight-gradient`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
dW.zero_()
for g in range(G):
    s, e = int(offs[g]), int(offs[g + 1])
    if e > s:
        dW[g] = (Xd[s:e].t() @ dYd[s:e]).float()
```

## Notes

- Zero-fill covers the empty experts (the "every element written"
  requirement — dW arrives NaN/777-prefilled).
- No gate weighting (already folded into dY per the statement).
- G ≤ 128 so the Python loop is short; each GEMM is fully batched
  over its group's rows.
