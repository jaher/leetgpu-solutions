# Fused Linear Cross Entropy — PyTorch (LeetGPU #129, hard)

Target: `python3 harness/test_phase2.py pytorch fused-linear-cross-entropy`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
zd = Xd @ Wd.t()                       # (N, V)
lse = torch.logsumexp(zd, dim=1)       # max-shifted internally
zt = zd[arange(N), targets.long()]
loss[0] = ((lse - zt).sum() / N).float()
```

## Notes

- The scalar output convention: loss[0] written (the harness
  NaN/777-prefills a (1,) buffer).
- torch.logsumexp handles the ±300-logit stability requirement.
- Statement example verified.
