# Multi-Head Latent Attention Decode — PyTorch (LeetGPU #114, hard)

Target: `python3 harness/test_phase2.py pytorch
multi-head-latent-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
qtil = torch.einsum("hd,hdr->hr", q[:, :d], W_UK.double())
scores = (torch.einsum("hr,sr->hs", qtil, c) +
          torch.einsum("ho,so->hs", q[:, d:], kpe)) / ((d + rope) ** 0.5)
a = torch.softmax(scores, dim=-1)
latent = a @ c
output.copy_(torch.einsum("hr,hrd->hd", latent, W_UV.double()).float())
```

c = kv_cache[:, :rank] plays both key and value; the rotary term uses
the shared k_pe. No per-head key materialization — the absorption is
the entire point of the problem.

## Notes

- Statement example verified: head 0 scores equal → uniform attention
  → [2, 3] through W_UV_0 = [[1,2],[3,4]]; head 1 scores [0.5774, 0]
  → weights [0.6405, 0.3595] through identity W_UV — exactly the
  published values.
- Edge cases: H=1/S=1 (single-position softmax), rank=1, d=1,
  rope-heavy (rope=64).
