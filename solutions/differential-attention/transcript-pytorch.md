# Differential Attention — PyTorch (LeetGPU #148, hard)

Target: `python3 harness/test_phase2.py pytorch differential-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
s1 = (Qd[:, h, :d] @ Kd[:, h, :d].t()) * scale     # map 1 scores
s2 = (Qd[:, h, d:] @ Kd[:, h, d:].t()) * scale     # map 2 scores
a1 = softmax(s1.masked_fill(~tril, -inf), -1)
a2 = softmax(s2.masked_fill(~tril, -inf), -1)
o = (a1 - lam * a2) @ Vd[:, h]                     # full 2d-wide V
rms = sqrt((o*o).mean(-1, keepdim=True) + 1e-5)
output.view(S, H, 2d)[:, h] = ((1 - lambda_init) * o / rms).float()
```

## Notes

- The two softmaxes are independent (each its own max-shift inside
  torch.softmax) — no shared normalization.
- Q/K/V are (S, H, 2d) — the statement tensors had to be reshaped
  from the (H, S, ·) habit (the spec's first draft had them wrong).
- Statement example verified.
