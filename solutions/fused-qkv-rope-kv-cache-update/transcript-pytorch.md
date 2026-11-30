# Fused QKV Projection with RoPE and KV Cache Update — PyTorch
# (LeetGPU #115, medium)

Target: `python3 harness/test_phase2.py pytorch
fused-qkv-rope-kv-cache-update`
Result: **PASS, all 5 cases** (fp64 torch-verified spec).

## Implementation

```python
qkv = x.double() @ W_qkv.double()
q = qkv[:, :H_q*D].view(B, H_q, D); k = ...; v = ...
c = cos_sin_cache.double()[p, :half]; s = cos_sin_cache.double()[p, half:]
def rope(t):
    t1, t2 = t[..., :half], t[..., half:]
    return torch.cat([t1*c[:,None,:] - t2*s[:,None,:],
                      t2*c[:,None,:] + t1*s[:,None,:]], dim=-1)
Q_out.copy_(rope(q).float())
for b in range(B):
    K_cache[b, :, p[b], :] = rope(k)[b].float()
    V_cache[b, :, p[b], :] = v[b].float()
```

## Bugs found and fixed

- v slice off-by-units: `qkv[:, (H_q+H_kv):N]` (head units) instead of
  `qkv[:, (H_q+H_kv)*D:N]` (column units) — same bug had been planted
  in the spec first and fixed there; the solution file then failed on
  the identical line. Lesson: when the spec fixes a slicing bug,
  grep the solution for the same pattern.

## Notes

- The per-b scatter loop is O(B) tiny host iterations; the heavy work
  (GEMM, rope) is fully vectorized.
- Statement example verified: Q_out = [0.5403023, 0.8414710],
  K_cache slot 1 = [-0.8414710, 0.5403023], slot 0 untouched.
