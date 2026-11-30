# RMS Norm Backward — PyTorch (LeetGPU #142, medium)

Target: `python3 harness/test_phase2.py pytorch rms-norm-backward`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
r = 1.0 / torch.sqrt((xd * xd).mean(dim=1) + eps)     # recomputed
xhat = xd * r[:, None]
g = dyd * wd[None, :]
dot = (g * xhat).sum(dim=1)
dx.copy_((r[:, None] * (g - xhat * (dot / C)[:, None])).float())
dweight.copy_((dyd * xhat).sum(dim=0).float())
```

## Notes

- The per-row statistic is recomputed from x (not saved from the
  forward pass) — the mean-square over C with the eps inside the
  sqrt after the mean (per the formula).
- Both outputs written fully (the harness 777-prefill check passes:
  every element written).
- Statement example verified.
