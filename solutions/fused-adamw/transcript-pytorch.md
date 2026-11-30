# Fused AdamW — PyTorch (LeetGPU #127, medium)

Target: `python3 harness/test_phase2.py pytorch fused-adamw`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
p *= (1.0 - lr * weight_decay)          # decoupled decay, pre-update
md.mul_(beta1).add_((1.0 - beta1) * g)
vd.mul_(beta2).add_((1.0 - beta2) * g * g)
p -= lr * (md / (1.0 - beta1**t)) / ((vd / (1.0 - beta2**t)).sqrt() + eps)
params.copy_(p.float()); m.copy_(md.float()); v.copy_(vd.float())
```

All three buffers updated in place; the weight decay is decoupled
(applied to θ, not folded into g — the AdamW-vs-Adam detail).

## Notes

- `.mul_/.add_` chains keep the fp64 tensors alive without extra
  allocations.
- Case mix: both statement examples, t=5 bias correction, wd=1 max,
  zero betas (bias corrections become 1), eps=1e-2, and t=100000
  (β^t underflows to 0 — denominators become exactly 1).
