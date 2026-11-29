# count-array-element — PyTorch transcript

## Goal

LeetGPU #43 (medium), phase 2, pure-torch path: equality count on the
GB10; `solve(inp, output, n, k)` fills the 1-element int32 tensor. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`output[0] = (inp == k).sum()` — the reference's two ops.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch count-array-element` → PASS (8
cases, exact).

## Benchmarks (GB10, sm_121; N=100M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton partials | 1.681 ms | 238 GB/s |
| pytorch (==).sum() — kept | 9.705 ms | 41 GB/s |

## Teaching pass

- The bool intermediate costs a full write+read pass at 100M — the
  fused compare-count kernel is 5.8× faster.
