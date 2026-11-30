# INT8 KV-Cache Attention — PyTorch (LeetGPU #96, medium)

Target: `python3 harness/test_phase2.py pytorch int8-kv-cache-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
Kd = K_int8.double() * k_scale.double()[:, :, None]     # (H, S, D)
Vd = V_int8.double() * v_scale.double()[:, :, None]
scores = torch.einsum("hd,hsd->hs", Qd, Kd) / math.sqrt(head_dim)
w = torch.softmax(scores, dim=-1)
output.copy_(torch.einsum("hs,hsd->hd", w, Vd).float())
```

Per-token dequantization folds the scale into the int8 value before
the dot; the softmax is over s per head. fp64 throughout the chain
(mirrors the CUDA reference), fp32 into the out buffer.

## Notes

- `output.copy_(...)` — the harness NaN/777-prefills the out buffer;
  copy_ covers all (H, D) positions.
- Statement example (H=1, S=3, D=4, scales 0.1) yields exactly
  [5, 6, 7, 8] as published — verified in the spec self-check.
- Case mix: statement example, H=1/S=1/D=8 (single-key softmax),
  full-range int8 (±127/±128 pinned), H=64 max heads, D=256 max dim,
  moderate H=16/S=512/D=128.
