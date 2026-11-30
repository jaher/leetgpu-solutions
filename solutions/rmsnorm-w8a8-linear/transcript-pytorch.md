# Fused RMSNorm and W8A8 Linear — PyTorch (LeetGPU #149, hard)

Target: `python3 harness/test_phase2.py pytorch rmsnorm-w8a8-linear`
Result: **PASS, all 6 cases** (fp64 torch-verified spec).

## Implementation

```python
rms = sqrt((xd*xd).mean(1) + 1e-6)
y = xd / rms[:, None] * gamma
s = y.abs().max(1).values / 127
q = where(s > 0, round(y / s.clamp(min=1e-30)[:, None]), 0).clamp(±127).int64
dots[:, j] = (q * W_i64[j]).sum(1)      # per-row exact int64 sums
output = s[:, None] * w_scale[None, :] * dots
```

## Bug found and fixed

- `q @ W.t()` with int64 operands raises `addmm_cuda not implemented
  for Long` on CUDA — int64 matmul doesn't exist there. Fix: a
  per-output-channel loop of exact int64 elementwise sums (N ≤ 16384
  iterations, each fully vectorized over M·K).

## Notes

- torch.round IS round-half-to-even ✓.
- Zero rows → s = 0 → the where-guard forces q = 0 (avoiding 0/0).
