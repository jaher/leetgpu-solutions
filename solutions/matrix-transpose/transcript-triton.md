# matrix-transpose — Triton transcript

## Goal

LeetGPU #3 (easy), phase 2, Triton path: `output(cols, rows) =
transpose(input(rows, cols))` fp32 on the GB10 (sm_121). Perf shape
7000×6000. `solve(inp, out, rows, cols)` fills the pre-allocated `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

BLOCK×BLOCK-tile programs: each program loads a (BLOCK, BLOCK) input tile
coalesced along cols, `tl.trans`s it in registers, and stores it
transposed (coalesced along the output's rows axis). The strided side of
the transpose is absorbed by L2 — the same structure as the phase-1
padded-smem kernel with Triton's tile abstraction doing the staging.
Masked edges for arbitrary rows/cols.

## Development

First design compiled and passed first try. The only tuning was the tile
edge (below); no correctness iterations.

## Verification

`python3 harness/test_phase2.py triton matrix-transpose` → PASS (13
cases: all upstream functional shapes + 517×307 + the 7000×6000 perf
shape, exact equality against `input.T.contiguous()`).

## Benchmarks (GB10, sm_121; 7000×6000 fp32, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=64 | 1.553 ms | 216 GB/s |
| triton BLOCK=32 | 1.588 ms | 212 GB/s |
| triton BLOCK=16 | 1.727 ms | 195 GB/s |
| mojo 16×16 | 1.612 ms | 208 GB/s |
| CUDA 16×16 padded smem (phase-1) | — | 209 GB/s (8192²) |
| pytorch copy_ | 2.630 ms | 128 GB/s |

BLOCK=64 at 216 GB/s is at the DRAM streaming peak for a 2-stream kernel
(the phase-1 CUDA kernel measured 209 GB/s on the same pattern).

## Teaching pass

- `tl.trans(a)` is a register-level transpose — combined with the
  reversed pointer indexing it implements the smem-tile transpose in one
  line; there is no shared memory to pad or bank-manage.
- The tile edge trades L2 locality against occupancy; 64 wins here
  (bigger tiles → better row locality per program), 16 loses 10%.
- torch's `copy_(transpose)` is 40% slower than the custom kernel — its
  transpose-copy path doesn't tile as aggressively on sm_121.
