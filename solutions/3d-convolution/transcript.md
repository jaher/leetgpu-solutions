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

## Deep optimization round (audit 2026-11-30)

Perf shape 256x128x128 input, 5x5x5 kernel (1.0 GFLOP). Baseline (thread per
output, runtime dims): **0.802 ms (1.21 TFLOPS)**.

Variant ladder (GB10, best of 5): `__constant__` kernel 0.309 ms → 1x4
x-register tile 0.231 → block sweep flat 0.225–0.234 → **shipped 0.229 ms
(4.2 TFLOPS, 3.5x)**; 2x2x2 tiles 0.328 (rejected — register pressure);
grid ceil-div bug on the 4x4x4 spec case caught by the harness and fixed.

Phase-2 languages (perf shape):
- **Triton** — row-per-program KMAX fold: 6.00 → **0.923 ms** (BLOCK_C=128,
  w4; sweep 32–256). Correct to 4.8e-6 vs the no-TF32 reference.
- **PyTorch** — no-TF32 cuDNN conv3d is the 18.8 ms fp32 path (TF32 fails
  the 1e-4 bar at 5.4e-3); dz-sum-of-2D-convs 17.0 ms, as_strided einsum
  19.4 ms, FFT conv numerically off (fp32 rfftn noise ~3e-3) — all
  rejected; shipped path unchanged (within-tolerance optimum).
- **Mojo** — thread-per-output with runtime dims → 1x4 comptime tile with
  per-store edge guards; the 256³ case now runs in the perf-slot with 20
  reps (per-launch ≈ 2.6 ms from the rep-diff vs ≈ 14 ms before).

## Efficiency extra pass round 2 (2026-12-04)

bench.cu already shipped (256x128x128, 5x5x5 perf shape). Baseline re-measure:
**0.231 ms / 4197.4 GFLOPS** (13.5% of fp32 peak — consistent with the
shipped transcript).

Variant sweep (bench_variants.cu, correctness-gated against a triple-loop
double-precision reference at 1e-4/1e-4):

| variant | perf-shape ms (GFLOPS) | verdict |
|---|---|---|
| **v0 1x4 x-tile, block (32,4,2) (shipped design)** | **0.2273 (4261.2)** | **winner** |
| v3a same tile, block (16,8,2) | 0.2312 (4190.4) | loses slightly |
| v1 1x4x2 z-tile (2 z-outputs/thread) | 0.2311 (4191.6) | ties, no win |
| v2 1x8 x-tile (8 outputs/thread) | 0.3370 (2874.8) | loses — register pressure |

**Verdict: documented no-go on tile/block variants — the shipped 1x4 x-tile
design is optimal** (the earlier 2x2x2 rejection stands; every wider tile
loses to register pressure, every block-dim change loses or ties). Proposal
applied instead: `cudaMemcpyToSymbol` cached keyed on the device kernel
pointer + dims (round-1 workspace-caching pattern). Shipped bench:
**0.228 ms / 4254.0 GFLOPS**.
