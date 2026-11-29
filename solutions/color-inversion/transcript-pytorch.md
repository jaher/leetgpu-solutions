# color-inversion — PyTorch transcript

## Goal

LeetGPU #7 (easy), phase 2, pure-torch path: in-place RGBA inversion on
the GB10; `solve(image, w, h)` mutates the tensor. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`v = image.view(h, w, 4); v[:, :, :3] = 255 - v[:, :, :3]` — the
reference's own idiom, in place (alpha slice untouched).

## Development

Single pass. (An initial spec draft compared a (h,w,4) expected tensor
against the flat image — torch.equal is shape-strict; fixed the spec.)

## Verification

`python3 harness/test_phase2.py pytorch color-inversion` → PASS (5
cases, exact).

## Benchmarks (GB10, sm_121; 4096×5120, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 0.865 ms | 146 GB/s |
| pytorch strided assign — kept | 1.534 ms | 55 GB/s |

## Teaching pass

- The strided last-dim slice assignment runs gather/scatter kernels in
  eager — fine for correctness, 2.5× off the flat custom kernel.
- `255 - v` on uint8 stays uint8 (no promotion surprises).
