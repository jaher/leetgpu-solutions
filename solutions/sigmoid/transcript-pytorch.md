# sigmoid — PyTorch transcript

## Goal

LeetGPU #68 (easy), phase 2, pure-torch path: `Y = sigmoid(X)` on the
GB10; `solve(x, y, n)` fills `y`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.sigmoid(x, out=y)` — sigmoid kept its out= kwarg through the 2.x
API consolidation (unlike relu/silu/gelu).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch sigmoid` → PASS (10 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch sigmoid(out=) — kept | 1.732 ms | 231 GB/s |
| triton BLOCK=1024 | 1.748 ms | 229 GB/s |

## Teaching pass

- The library sigmoid at out= is at the DRAM peak — for transcendentAL
  elementwise ops the fused library kernel and a custom kernel measure
  the same (the special-function throughput exceeds the memory bound).
