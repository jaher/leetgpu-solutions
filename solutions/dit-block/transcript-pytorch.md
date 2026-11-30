# Diffusion Transformer Block — PyTorch (LeetGPU #116, hard)

Target: `python3 harness/test_phase2.py pytorch dit-block`
Result: **PASS, all 3 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
mod = F.silu(cd) @ W_ada.t() + b_ada        # (B, 3072) → 6×512 slices
h  = _ln(xd) * (1 + alp_a[:, None]) + gam_a[:, None]
qkv = h @ W_qkv.t() + b_qkv                 # (B, T, 1536) → (B,T,3,8,64)
attn = softmax(q@k^T/8, -1) @ v             # bidirectional, 8 heads
x1 = xd + g_a[:, None] * (attn_flat @ W_o.t() + b_o)
h2 = _ln(x1) * (1 + alp_m[:, None]) + gam_m[:, None]
f2 = gelu_tanh(h2 @ W_fc1.t() + b_fc1) @ W_fc2.t() + b_fc2
out = x1 + g_m[:, None] * f2
```

## Notes

- LN with NO learned affine (adaLN supplies scale/shift), eps 1e-6.
- Weight views: each packed matrix sliced then `.view(out, in)` —
  the flat-buffer offsets are the single source of truth.
- GELU tanh approx; fp64 GEMMs (fp32/TF32 would exceed tolerance).
