# color-inversion — Triton transcript

## Goal

LeetGPU #7 (easy), phase 2, Triton path: IN-PLACE inversion of the RGB
channels (0–2) of a uint8 RGBA image, alpha (channel 3) unchanged. Perf
4096×5120 (84 MB). Exact compare. `solve(image, w, h)` mutates `image`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One thread per pixel: three uint8 loads at 4p/4p+1/4p+2, `255 - v`
stores; channel 3 never touched (the ×4 stride keeps alpha out by
construction). uint8 arithmetic in Triton: loads are uint8, `255 - r`
stays in range.

## Development

First try passed. (The spec's first draft had a shape bug — expected
tensor kept (h, w, 4) vs the flat mutated image; torch.equal needs
identical shapes. Fixed the spec, not the solution.)

## Verification

`python3 harness/test_phase2.py triton color-inversion` → PASS (5
cases: the statement example, 3×1, 1×3, 517×307, 4096×5120 random —
exact, alpha equality included).

## Benchmarks (GB10, sm_121; 4096×5120, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 0.865 ms | 146 GB/s (126 MB moved) |
| pytorch strided assign | 1.534 ms | 55 GB/s |

uint8 elementwise is byte-bound; the ×4 stride with 3-of-4 bytes used
gives ~146 GB/s real traffic — consistent with the interleaved-access
pattern class.

## Teaching pass

- In-place uint8 channel ops: the ×4 pixel stride IS the alpha
  protection — no masking needed.
- torch's `v[:, :, :3] = 255 - v[:, :, :3]` runs advanced-indexing
  kernels (2.5× slower) — strided slicing on the last dim is the slow
  path for eager.
