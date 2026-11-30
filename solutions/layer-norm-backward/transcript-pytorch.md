# Layer Norm Backward — PyTorch (LeetGPU #144, medium)

Target: `python3 harness/test_phase2.py pytorch layer-norm-backward`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
xhat = (xd - mean[:, None]) * rstd[:, None]
g = dyd * gamma[None, :]
mg = g.mean(dim=1); mgx = (g * xhat).mean(dim=1)
dx = rstd[:, None] * (g - mg[:, None] - xhat * mgx[:, None])
dgamma = (dyd * xhat).sum(dim=0); dbeta = dyd.sum(dim=0)
```

## Notes

- The saved mean/rstd are inputs (not recomputed) — this is the
  difference from the fused-residual-add-layernorm variant (#143)
  which saves statistics as OUTPUTS.
- All three outputs written fully (777-prefill check passes).
- Statement example verified.
