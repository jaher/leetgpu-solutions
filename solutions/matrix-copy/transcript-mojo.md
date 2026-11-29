# matrix-copy — Modular Mojo transcript

## Goal

LeetGPU #31 (easy), phase 2, Mojo path: `B(N,N) = A(N,N)` fp32 on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Flat one-thread-per-element copy (the matrix is contiguous — a memcpy).
Block 256. This is the same kernel shape as vector-addition minus the add.

## Development

First try passed (the pattern is fully established by now; no new Mojo
gates).

## Verification

`python3 harness/test_phase2.py mojo matrix-copy` → PASS (3 cases: 2×2,
odd 517×517, 1000×1000 — worst 0.0 exact).

## Benchmarks (GB10, sm_121; N=4096, 50-run mean, host clock)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 0.579 ms | 232 GB/s |
| mojo 256 | 0.585 ms | 229 GB/s |
| pytorch copy_ | 0.591 ms | 227 GB/s |
| CUDA v1 scalar (phase-1) | — | 232.5 GB/s (32M) |

## Teaching pass

- All three frameworks land within 2% on a pure copy — at the DRAM
  streaming peak the launch overhead differences (Mojo's host clock
  includes enqueue cost) wash out at 32M elements.
- The phase-1 float4 variant (220 GB/s) remains the cautionary tale:
  wider loads don't help a bandwidth-bound copy.
