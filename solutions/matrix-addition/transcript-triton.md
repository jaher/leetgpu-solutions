# matrix-addition — Triton transcript

## Goal

LeetGPU #8 (easy), phase 2, Triton path: `C = A + B` on 4096×4096 fp32
matrices on the GB10 (sm_121). `solve(a, b, c, n)` fills `c`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Flat 1D masked-tail elementwise over N² elements — contiguous matrices,
so 2D indexing is pure overhead (same call as matrix-copy).

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton matrix-addition` → PASS (5
cases: N=1..4096 incl. the odd 1023, exact equality).

## Benchmarks (GB10, sm_121; N=4096, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch add(out=) | 0.883 ms | 228 GB/s |
| triton BLOCK=1024 | 0.891 ms | 226 GB/s |
| CUDA v1 scalar (phase-1, vector-addition) | — | 232 GB/s |

## Teaching pass

- Matrix addition IS vector addition on contiguous storage — the same
  3-tensor streaming kernel, 226–228 GB/s (DRAM peak).
