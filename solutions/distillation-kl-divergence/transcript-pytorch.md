# Distillation KL Divergence — PyTorch (LeetGPU #150, medium)

Target: `python3 harness/test_phase2.py pytorch
distillation-kl-divergence`
Result: **PASS, all 8 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
a = teacher_logits.double() / temperature
b = student_logits.double() / temperature
lse_a = torch.logsumexp(a, dim=1)     # stable (torch shifts internally)
lse_b = torch.logsumexp(b, dim=1)
log_p = a - lse_a[:, None]
log_q = b - lse_b[:, None]
kl.copy_((torch.exp(log_p) * (log_p - log_q)).sum(dim=1).float())
```

No T² factor (per the statement); the temperature only scales the
logits before the softmax.

## Notes

- torch.logsumexp is max-shifted internally — safe for ±500 logits.
- V=1 edge: p = q = 1, kl = 0 exactly.
- Identical teacher/student rows give kl = 0 (up to fp roundoff).
