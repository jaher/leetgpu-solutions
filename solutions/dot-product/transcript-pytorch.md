# dot-product — PyTorch transcript

## Goal

LeetGPU #17 (medium), phase 2, pure-torch path: `result[0] = A·B` on
the GB10; `solve(a, b, result, n)` fills the 1-element tensor. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`result[0] = torch.dot(a, b)` — cuBLAS dot (fused multiply-reduce).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch dot-product` → PASS (8 cases,
1e-5).

## Benchmarks (GB10, sm_121; N=4M, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton partials | 0.1365 ms | 246 GB/s* |
| pytorch torch.dot — kept | 0.1469 ms | 228 GB/s |

## Teaching pass

- torch.dot is the library dot with no intermediate — 228 GB/s on this
  shape is the streaming pace.
