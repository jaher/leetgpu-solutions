# matrix-copy — PyTorch transcript

## Goal

LeetGPU #31 (easy), phase 2, pure-torch path: `B(N,N) = A(N,N)` fp32 on
the GB10; `solve(a, b, n)` fills the pre-allocated `b`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`b.copy_(a)` — the library's contiguous d2d copy (a cudaMemcpyAsync-like
path for same-dtype contiguous tensors).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch matrix-copy` → PASS (7 cases,
exact).

## Benchmarks (GB10, sm_121; N=4096, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 0.579 ms | 232 GB/s |
| mojo 256 | 0.585 ms | 229 GB/s |
| pytorch copy_ | 0.591 ms | 227 GB/s |

## Teaching pass

- torch's d2d contiguous copy is within 2% of a hand kernel — for pure
  memcpy the library dispatch is already the DMA-class path.
