# Transcript — moe-token-dispatch (PyTorch, GB10)

**Problem (#91, medium):** stable per-expert token compaction, same
contract.

## Design

Five tensor ops:

```python
order = torch.argsort(expert_idx, stable=True)   # ascending token ids
counts = torch.bincount(expert_idx, minlength=E)
offs = torch.cumsum(counts, 0) - counts          # exclusive expert base
rank = torch.arange(T) - offs[expert_idx[order]] # within-expert slot
dx[expert_idx[order] * capacity + rank] = x[order]
```

`argsort(stable=True)` is the whole trick: it orders tokens by
expert with ties broken by original index — exactly the required
per-expert ascending order. `dx.zero_()` first (positions beyond
counts are unconstrained but the buffer arrives 777-prefilled).

First try — no bugs.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh moe-token-dispatch --skip-cuda
PASS moe-token-dispatch (triton:PASS pytorch:PASS mojo:PASS )
```
