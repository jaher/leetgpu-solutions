# Gated Attention — PyTorch (LeetGPU #147, hard)

Target: `python3 harness/test_phase2.py pytorch gated-attention`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
G = Xd @ W_gd                       # (M, DM) — (in, out) layout
for j in range(h):
    sl = slice(j*dk, (j+1)*dk)
    sc = Qd[:, sl] @ Kd[:, sl].t() / (dk**0.5)
    sc = sc.masked_fill(~tril_mask, -inf)
    output[:, sl] = (softmax(sc, -1) @ Vd[:, sl]) * sigmoid(Gd[:, sl])
```

## Notes

- The causal mask is shared across heads (same tril); the scale is
  per-head (1/√dk).
- M=1 edge: causal mask trivially all-true.
- dk=1 edge (h = d_model): 1-wide heads still work.
- Statement example verified.
