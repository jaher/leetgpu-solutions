# softmax — PyTorch transcript

## Goal

LeetGPU #5 (medium), phase 2, pure-torch path: global 1-D softmax on
the GB10; `solve(inp, out, n)` fills `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Compose out-capable ops: `torch.exp(inp − m, out=out)` seeds the buffer
with the exponentials, `torch.sum(out)` (in-place safe — read only),
`out.div_(s)` normalizes. Max-subtraction keeps the ±1000-class inputs
stable (the [1000,1,2,3] case).

## Development

Single pass. F.softmax allocates (0.109 ms); the composed chain reuses
the out buffer for the exps and divides in place (0.0286 ms — 3.8×).

## Verification

`python3 harness/test_phase2.py pytorch softmax` → PASS (10 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=500k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch composed — kept | 0.0286 ms | 210 GB/s |
| triton 4-kernel partials | 0.0286 ms | 210 GB/s |
| F.softmax (allocates) | 0.1094 ms | 55 GB/s |

## Teaching pass

- exp(out=) → sum → div_ is the allocation-free softmax: the out buffer
  doubles as the exp workspace, and div_ is in-place.
- The composed chain ties the custom 4-kernel Triton path exactly —
  both are 3 kernels over the same data.
