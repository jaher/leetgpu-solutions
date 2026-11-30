# Attention with Sinks — PyTorch (LeetGPU #112, medium)

Target: `python3 harness/test_phase2.py pytorch attention-with-sinks`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
S = Qd @ Kd.t() / (d ** 0.5)
idx = torch.arange(M, device=Q.device)
allowed = (idx[None,:] <= idx[:,None]) & \
          ((idx[None,:] < num_sinks) |
           (idx[None,:] >= idx[:,None] - window_size + 1))
S = S.masked_fill(~allowed, float("-inf"))
output.copy_((softmax(S, -1) @ Vd).float())
```

The allowed-set mask is one broadcast boolean expression; every row
has at least one allowed key (j = i is always causal and either a
sink or in-window since ws >= 1), so softmax has no all-masked row.

## Notes

- Statement example verified: identity Q/K, ramp V, ns=1 ws=2 →
  rows [1..4], [3.4898...], [5.7112...], [8.6149...] exactly as
  published (query 3 attends {0, 2, 3}).
- Edge cases in the spec exercise the mask algebra: ns=M (sinks
  swallow the whole causal range), ws=M (window swallows it), ws=1
  (self + sinks), M=1.
