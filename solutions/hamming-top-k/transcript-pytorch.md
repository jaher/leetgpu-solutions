# Hamming Top-K Search — PyTorch (LeetGPU #122, medium)

Target: `python3 harness/test_phase2.py pytorch hamming-top-k`
Result: **PASS, all 7 cases, first try** (int spec).

## Implementation

```python
q = query.to(torch.int64) & 0xFFFFFFFF
c = codes.view(N, 8).to(torch.int64) & 0xFFFFFFFF
dist = Σ_w popcount(q[w] ^ c[:, w])   # SWAR bit tricks
order = torch.argsort(dist, stable=True)[:k]
output.copy_(order.to(torch.int32))
```

The `& 0xFFFFFFFF` mask makes the raw 32-bit patterns unsigned
("int32 is only the storage type"), so the sign bit is just bit 31.

## Notes

- `stable=True` argsort gives the tie rule (equal distance → lower
  index first) for free; the answer is unique by construction.
- k = N works (full sort); N=1 trivially.
