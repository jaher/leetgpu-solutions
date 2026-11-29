# rgb-to-grayscale — Triton transcript

## Goal

LeetGPU #66 (easy), phase 2, Triton path: `gray[p] = 0.299·R + 0.587·G +
0.114·B` from a flat (h·w·3) RGB buffer on the GB10 (sm_121). Perf
2048×2048 (4M pixels). atol=rtol=1e-5. `solve(inp, out, w, h)` fills
`out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One thread per pixel: three strided loads (3p, 3p+1, 3p+2), one
weighted sum, one store. The ×3 stride means each warp touches 3 cache
lines per 32 pixels — same pattern as the phase-1 CUDA kernel, whose
float4 attempt was REJECTED there (misaligned pixel-boundary spans made
it 0.78× slower); scalar strided loads coalesce across the warp.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton rgb-to-grayscale` → PASS (5
cases: the statement's R/G/B/gray example, 3×1, 1×3, 517×307, 2048²
random, 1e-5).

## Benchmarks (GB10, sm_121; 4096² = 16M pixels, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.579 ms | 170 GB/s |
| pytorch strided+mad chain | 5.174 ms | 52 GB/s |
| CUDA scalar (phase-1, 32M px) | — | 242 GB/s |

170 GB/s at 16M px vs the phase-1 242 GB/s at 32M px — the strided
read's sector efficiency improves with more parallelism (larger arrays
hide the 3-line-per-warp fetch pattern better); the phase-1 note stands:
a SoA layout would vectorize, but the spec fixes the (H,W,3) layout.

## Teaching pass

- Interleaved-channel reads (×3 stride) cost the same sector efficiency
  as interleaved writes (interleave #63) — ~75% of streaming peak,
  recovering with scale.
- Weight order R=0.299/G=0.587/B=0.114 (green dominates) — the random-
  channel test catches swaps; a uniform image would not.
