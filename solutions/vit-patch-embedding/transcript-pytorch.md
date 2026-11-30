# Vision Transformer Patch Embedding — PyTorch (LeetGPU #118, medium)

Target: `python3 harness/test_phase2.py pytorch vit-patch-embedding`
Result: **PASS, all 6 cases** (fp64 torch-verified spec).

## Implementation

```python
unf = F.unfold(img.view(B, C, H, W), (P, P), stride=(P, P))  # (B, C*P*P, N)
w = patch_weight.double().view(D, C * P * P)
tok = torch.einsum("bpn,dp->bnd", unf.double(), w) + patch_bias.double()
seq[:, 1:] = tok
seq[:, 0] = cls_token.double()
output.copy_((seq + pos_embed.double()[None]).float())
```

`F.unfold` extracts the non-overlapping P×P patches flattened in
(c, i, j) order — exactly matching patch_weight (D, C, P, P) viewed
as (D, C*P*P). The CLS row is copied per batch (not projected), then
pos_embed broadcast over the (N+1) sequence rows.

## Notes

- Spec fixes along the way (before they could mask solution bugs):
  pos_embed generator sized (H//P + 1, D) ignoring the W grid — must
  be ((H//P)*(W//P) + 1, D); a `W//P` reference inside cases() hit
  the patch_weight tensor `W` in scope instead of the int `Wd`; and
  torch.rand with computed ints needs an explicit tuple size.
- Statement example verified: [0.5, -0.5], [2, 5], [5, 6], [12, 11],
  [15, 12] exactly as published.
