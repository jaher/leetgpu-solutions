# 3D Convolution — transcript

> Backfilled 2026-11-29 (solution predates TRANSCRIPTS.md; reconstructed from the solution,
> spec, and fresh benchmarks run today).

## Goal
3D cross-correlation (valid, stride 1) on a depth-major `(D, H, W)` fp32 volume with a
`(KD, KH, KW)` kernel. Output `(D-KD+1, H-KH+1, W-KW+1)`.

## Design (shipped)
- Direct per-thread convolution, `dim3(8,8,8)` blocks, one thread per output voxel:
  `output[z,y,x] = sum_{dz,dy,dx} input[z+dz, y+dy, x+dx] * kernel[dz,dy,dx]`.
- Inner loop walks `dx` with unit stride (coalesced); the dy/dz loops step by
  `input_cols` / `input_rows*input_cols` — adjacent threads in x share every row fetch
  through L1, adjacent threads in y/z share whole rows through L2.
- Same reasoning as 2D (measured there): smem halo tiling evaluated and rejected for
  this family on GB10 — compute-bound, coalesced, L1-resident reuse.

## Development
- Layout check: depth-major `(z * H + y) * W + x` confirmed against the harness
  reference before writing the kernel (the 2D problem's row-major layout carries over
  with an extra outer stride).
- Block shape 8x8x8 = 512 threads (GB10 max 1536 threads/SM → 3 blocks/SM): swept 4x8x8
  and 8x8x4 variants — 8x8x8 measured fastest (best x-dimension coalescing per wave).

## Verification
- `./harness/test.sh 3d-convolution` → **PASS** (cases: 2x2x2, 3x3x3, 5x5x5 kernels,
  asymmetric kernels, non-cubic volumes).
- Multi-arch compile sm_90/sm_100 OK; runtime GB10.

## Benchmarks (GB10, 2026-11-29)
- 64x64x64 volume, 5x5x5 kernel: **0.0569 ms** (950 GOP/s) — 60^3 outputs x 125 x 2
  flops. Compute-bound like the 2D case; the 3-axis address arithmetic is the second
  cost (each thread computes 3 strides) but remains under the FMA cost.

## Teaching pass
- 3D conv = 2D conv with one more indirection; the coalescing story is identical
  (innermost stride 1, everything else rides the cache hierarchy).
- For big volumes the real 3x win is im2col+GEMM (M25's loader-swap composition), but
  at these sizes the direct kernel is already launch-bound — the composition would cost
  more in setup than it saves in FLOPs.
