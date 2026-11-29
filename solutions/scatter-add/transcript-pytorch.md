# scatter-add — PyTorch transcript

## Goal

LeetGPU #125 (medium), phase 2, pure-torch path: index_add_ row-scatter
on the GB10; `solve(src, index, output, n, d, m)` fills `output`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`output.zero_(); output.index_add_(0, index.long(), src)` — the
library's row-gather with internal atomics.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch scatter-add` → PASS (5 cases,
1e-4).

## Benchmarks (GB10, sm_121; N=1M, D=128, M=50k, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-atomic | 5.087 ms | 106 GB/s |
| pytorch index_add_ — kept | 5.343 ms | 101 GB/s |

## Teaching pass

- index_add_ ties the custom row-atomic kernel within 5% — the atomic
  serialization dominates both.
