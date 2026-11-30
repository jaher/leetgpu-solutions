# Fused Residual Add and LayerNorm with Saved Statistics — PyTorch
# (LeetGPU #143, hard)

Target: `python3 harness/test_phase2.py pytorch
fused-residual-add-layernorm`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
hd = x.double() + residual.double()
mu = hd.mean(dim=1)
var = ((hd - mu[:, None]) ** 2).mean(dim=1)
r = 1.0 / torch.sqrt(var + eps)
residual_out.copy_(hd.float()); mean.copy_(mu.float()); rstd.copy_(r.float())
y.copy_(((hd - mu[:, None]) * r[:, None] * gamma + beta).float())
```

## Notes

- Four outputs (y, residual_out, mean, rstd) all written.
- fp64 mean/var handles the ±1000-mean case without cancellation
  loss (the statement's "numerically stable way" note).
