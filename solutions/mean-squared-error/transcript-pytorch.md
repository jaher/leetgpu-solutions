# mean-squared-error — PyTorch transcript

## Goal

LeetGPU #27 (medium), phase 2, pure-torch path: `mse[0] = mean((p−t)²)`
on the GB10; `solve(p, t, mse, n)` fills the 1-element tensor. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`d = p − t; mse[0] = torch.mean(d * d)` — three kernels (sub, mul,
mean-reduce) plus the scalar write.

## Development

Single pass. No out= on mean; the scalar write is the contract.

## Verification

`python3 harness/test_phase2.py pytorch mean-squared-error` → PASS (7
cases, 1e-5/1e-4).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton fused sqsum | 1.668 ms | 240 GB/s |
| pytorch composed — kept | 5.217 ms | 77 GB/s |

## Teaching pass

- The composed chain materializes two 200 MB intermediates (d, d*d) —
  the 3.1× gap to the fused kernel is exactly that traffic.
