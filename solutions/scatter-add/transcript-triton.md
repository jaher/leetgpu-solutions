# scatter-add — Triton transcript

## Goal

LeetGPU #125 (medium), phase 2, Triton path: `output.zero_();
output.index_add_(0, index, src)` — row-scatter with additive
duplicates, src (N, D) fp32, index (N,) int32, output (M, D).
atol=rtol=1e-4. Perf N=1M, D=128, M=50000.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per source row: load the row's D-vector (BLOCK_D ≥ D,
masked tail), `tl.atomic_add` into `output[index]`. Duplicate indices
serialize on the same output row's floats — expected for scatter-add.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton scatter-add` → PASS (5 cases:
the statement's 4×2 example, N=1, 64×8, 1024×32, and the 1M×128 perf
shape with 20-way average duplication, 1e-4 vs index_add_).

## Benchmarks (GB10, sm_121; N=1M, D=128, M=50k, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-atomic | 5.087 ms | 106 GB/s |
| pytorch index_add_ | 5.343 ms | 101 GB/s |
| CUDA row-per-thread atomic (phase-1) | — | ~110 GB/s |

106 GB/s — the scatter's random-order atomics on 50k output rows (20
duplicates each) bound both custom and library paths identically.

## Teaching pass

- Scatter-add's ceiling is atomic serialization on hot rows, not
  bandwidth — every implementation (custom row-atomics, index_add_,
  phase-1 CUDA) lands within 5% at this shape.
- BLOCK_D ≥ D with a masked tail keeps D runtime; the atomic mask is
  the same mask (no double-counting at the tail).
