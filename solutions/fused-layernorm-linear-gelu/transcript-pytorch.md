# Fused LayerNorm Linear GELU — PyTorch (LeetGPU #131, medium)

Target: `python3 harness/test_phase2.py pytorch
fused-layernorm-linear-gelu`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
mu = xd.mean(dim=1, keepdim=True)
var = ((xd - mu) ** 2).mean(dim=1, keepdim=True)      # biased
xhat = (xd - mu) / torch.sqrt(var + eps) * gamma + beta
h = xhat @ Wd + bias
y = h * 0.5 * (1.0 + torch.erf(h / math.sqrt(2.0)))   # exact erf GELU
```

## Notes

- Exact erf GELU (NOT tanh) per the statement.
- Statement example verified: [−0.1587, 3.9999], [0, 0.8413].
- Large-offset case (−1000) handled by fp64 mean/var.
