# reduction — PyTorch transcript

## Goal

LeetGPU #4 (medium), phase 2, pure-torch path: `out[0] = sum(inp)` on
the GB10 with the reference's fp64 numerics. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`out[0] = torch.sum(inp.double()).float()` — verbatim the reference's
arithmetic (fp64 accumulation then truncate to fp32), which the 1e-5
tolerance is defined against.

## Development

Single pass. torch.sum in fp32 alone might also pass (the triton fp32
tree does), but the fp64 spelling is contract-exact and costs nothing
at correctness time.

## Verification

`python3 harness/test_phase2.py pytorch reduction` → PASS (8 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=4M, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| torch.sum fp32 | 0.0192 ms | 875 GB/s* |
| pytorch double-sum — kept | 0.3452 ms | 49 GB/s |
| triton atomic tree | 0.0171 ms | 979 GB/s* |

*L2-resident at this size (16 MB input vs 24 MB L2).

## Teaching pass

- The fp64 contract doubles the traffic (dtype conversion) — the price
  of matching the reference's accumulation exactly.
- torch.sum's fp32 path is already a tree (pairwise) — its 875 GB/s
  matches the custom kernel.
