# rgb-to-grayscale — PyTorch transcript

## Goal

LeetGPU #66 (easy), phase 2, pure-torch path: RGB→gray weighted sum on
the GB10; `solve(inp, out, w, h)` fills the flat `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Flat strided channel views (`inp[0::3]` etc.) with a mad chain:
`torch.mul(r, 0.299, out=out)` seeds the buffer, then two `add_` of the
scaled G/B views. Avoids the (h, w, 3) view + flatten entirely — the
out= form requires matching 1-D shapes and torch resizes (with a
deprecation warning) when it doesn't.

## Development

First attempt used the reference's `rgb.view(h, w, 3)` and `torch.mul
(rgb[:,:,0], 0.299, out=out)` — torch resized `out` to (h, w) with a
deprecation warning and the subsequent check failed on shape. Switched
to the flat strided views: same math, no resize, out stays 1-D.

## Verification

`python3 harness/test_phase2.py pytorch rgb-to-grayscale` → PASS (5
cases, 1e-5).

## Benchmarks (GB10, sm_121; 4096² = 16M pixels, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.579 ms | 170 GB/s |
| pytorch strided+mad chain — kept | 5.174 ms | 52 GB/s |

## Teaching pass

- Strided views (`inp[0::3]`) express channel separation without a
  reshape — and keep 1-D out= contracts intact.
- out= with a shape-mismatched tensor RESIZES (deprecated, warned) —
  never rely on it; match shapes explicitly.
