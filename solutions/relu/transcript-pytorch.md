# relu — PyTorch transcript

## Goal

LeetGPU #21 (easy), phase 2, pure-torch path: `out = max(0, x)` fp32 on
the GB10; `solve(inp, out, n)` fills the pre-allocated `out`. No custom
CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.clamp(inp, min=0.0, out=out)` — clamp with min=0 IS relu, and
unlike `torch.relu` (which lost its `out=` kwarg in the 2.x API
consolidation) it writes into the caller's buffer.

## Development

First attempt `torch.relu(inp, out=out)` raised `TypeError: relu() got an
unexpected keyword argument 'out'` — torch 2.14 has no out= form for relu
(verified: neither torch.relu nor F.relu accept out). Switched to
clamp(min=0, out=): same kernel, out-capable. copy_(relu) would work too
but allocates an intermediate (measured 2× slower below).

## Verification

`python3 harness/test_phase2.py pytorch relu` → PASS (8 cases, exact).

## Benchmarks (GB10, sm_121; N=25M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch clamp(min=0, out=) | 0.847 ms | 236 GB/s |
| triton BLOCK=1024 | 0.854 ms | 234 GB/s |
| copy_(relu) (allocates) | 1.688 ms | 119 GB/s |

## Teaching pass

- When an op lacks `out=`, look for the clamp/threshold spelling that
  has it — clamp(min=0) is exactly relu and keeps the fill-the-caller's-
  buffer contract without an intermediate.
- 236 GB/s: the library clamp kernel is at the DRAM streaming peak; no
  custom kernel can beat it.
