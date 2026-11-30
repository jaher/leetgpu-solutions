# Transcript — sorting (PyTorch, GB10)

**Problem (#15, hard):** ascending fp32 sort, in-place, exact under
IEEE total order (-0.0 before +0.0; the CUDA harness compares
bitwise).

## Design

Sort in KEY space, three vectorized ops:

```python
u = data.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
keys = where(u >> 31 == 1, ~u & 0xFFFFFFFF, u | 0x80000000)
sk = torch.sort(keys).values
outk = where(sk >= 0x80000000, sk & 0x7FFFFFFF, ~sk & 0xFFFFFFFF)
data.copy_(outk.to(torch.int32).view(torch.float32))
```

- The sign-magnitude transform maps fp32 to order-preserving uint32
  (negatives `~bits`, positives `bits | 2^31`); sorting the keys and
  inverting gives the exact IEEE total order, -0.0 (0x7FFFFFFF)
  before +0.0 (0x80000000).
- `torch.sort` on int64 keys is stable; int64 keeps the bitwise ops
  positive (int32 `~` would sign-extend).
- `data.copy_(... .view(torch.float32))` writes the bit-exact result
  back in place.

The int64 round-trip is the whole trick: torch has no fp32 bitcast
primitive as clean as Triton's `bitcast=True`, but `view(torch.int32)
→ int64 → bit math → int32 → view(torch.float32)` is exact and
branch-free. First try — no bugs.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sorting --skip-cuda
PASS sorting (triton:PASS pytorch:PASS mojo:PASS )
```
