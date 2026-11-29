# matrix-copy — Triton transcript

## Goal

LeetGPU #31 (easy), phase 2, Triton path: `B(N,N) = A(N,N)` fp32 on the
GB10 (sm_121). Perf shape N=4096 (32M elements, 128 MB each way).
`solve(a, b, n)` fills the pre-allocated `b`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Flat 1D masked-tail copy over N*N elements — the matrix is contiguous
(row-major, no stride tricks in the spec), so 2D indexing would be pure
overhead. This is a memcpy.

## Development

First try passed. No iterations.

## Verification

`python3 harness/test_phase2.py triton matrix-copy` → PASS (7 cases:
N=1..4096 incl. the odd 1023, exact equality).

## Benchmarks (GB10, sm_121; N=4096, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 0.579 ms | 232 GB/s |
| mojo 256 | 0.585 ms | 229 GB/s |
| pytorch copy_ | 0.591 ms | 227 GB/s |
| CUDA v1 scalar (phase-1) | — | 232.5 GB/s (32M) |

All at the DRAM streaming peak — a pure copy saturates it identically in
every framework (the phase-1 float4 variant was actually *slower*, 220
GB/s; instruction count doesn't matter at DRAM bound).

## Teaching pass

- A contiguous matrix copy IS a vector copy — flattening beats 2D tiling
  because there is no reuse to exploit and no strided access to repair.
- The 2-stream streaming peak (~232 GB/s on GB10) is the same number the
  add/relu kernels hit: any 1-read-1-write kernel with coalesced access
  lands there.
