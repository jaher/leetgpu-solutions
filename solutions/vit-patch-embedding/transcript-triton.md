# Vision Transformer Patch Embedding — Triton (LeetGPU #118, medium)

Target: `python3 harness/test_phase2.py triton vit-patch-embedding`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/vit-patch-embedding.py`).

## Design

- `_cls_kernel[(1,)]` — writes row 0 of EVERY batch (cls + pos[0]);
  the first draft wrote only batch 0 (single store at o_ptr + offs,
  no b index) — cases with B > 1 kept the 777 sentinel in
  out[b>0, 0, :]. Fix: b range loop inside the kernel.
- `_patch_kernel[(B, N, ceil(D/32))]` — one program per (batch,
  patch, d-tile): fp64 fold over (C, P, P) with the image gather
  `(b*C + c)*H + py*P + i) * W + px*P + j` and the row-major
  patch_weight[d, c, i, j] flat index, then + bias + pos[n+1].

## Triton fold-axis notes

- `tl.sum(x, axis=[0,1,2])` is not supported (list axis → TypeError);
  sequential `tl.sum(tl.sum(tl.sum(...)))` instead.
- `x[..., None]` indexing trips `unsupported tensor index:
  constexpr[Ellipsis]` — explicit `[:, :, :, None]` slices.
- The 4-d fold needs consistent axis order (D, C, P, P): c/i/j built
  with leading None and trailing None extensions respectively, image
  gather broadcast against `im4 = (i4<P) & (j4<P) & (c4<C)`, weight
  rows via `offs_d[:, None, None, None] * (C*P*P) + (c4*P + i4)*P + j4`.
- C ≤ 4 and P ≤ 32 fit the fixed arange(0,4)/arange(0,32) lane
  budgets from the constraints.

## Notes

- Statement example verified in the spec: output row 1 = [2, 5]
  (patch [1,2,5,6] projected by the top-left/bottom-right filters →
  [1, 6], + pos [1, -1]).
