# Kimi Delta Attention — PyTorch (LeetGPU #120, medium)

Target: `python3 harness/test_phase2.py pytorch kimi-delta-attention`
Result: **PASS, all 7 cases** (fp64 torch-verified spec).

## Implementation

```python
for b in range(B):
    S = torch.zeros(d, d, dtype=torch.float64, device=...)
    for t in range(T):
        a = alpha[b, t].double(); bt = beta[b, t].double()
        k = K[b, t].double(); v = V[b, t].double()
        Sd = S * a[:, None]                       # Diag(alpha) S
        S = Sd - (bt * k[:, None]) @ (k[None, :] @ Sd) \
                 + (bt * k[:, None]) @ v[None, :]
        output[b, t] = (S.t() @ Q[b, t].double()).float()
```

## Bug found and fixed

- The first draft (and the spec reference) evaluated
  `S*a[:,None] − (bt·k)·(k^T @ S) + …` as one expression: the `k^T @ S`
  term used the PRE-decay S. The formula decays FIRST, then applies
  the delta correction to the decayed state. The kernel (written
  straight from the formula's op order) was correct — the torch sim
  of the kernel's op sequence vs the reference isolated which side
  was wrong. Fixed in both the spec and this file.

## Notes

- Sequential double loop (b, t) with vectorized d — the recurrence
  has no chunkwise shortcut implemented here; correctness first.
