# layer-normalization — PyTorch transcript

## Goal

LeetGPU #113 (medium), phase 2, pure-torch path: row-wise LayerNorm on
the GB10; `solve(inp, weight, bias, out, n, c, eps)` fills `out`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference chain (mean, biased var, normalize, affine, copy_).
F.layer_norm would fuse it — measured separately.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch layer-normalization` → PASS (6
cases, 1e-4).

## Benchmarks (GB10, sm_121; N=65536, C=512, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.layer_norm | 1.177 ms | 228 GB/s |
| triton row-per-program | 1.186 ms | 226 GB/s |
| pytorch chain — kept | 7.040 ms | 38 GB/s |

## Teaching pass

- The explicit chain is 6× F.layer_norm — use the fused library op
  when the contract allows; the kept path mirrors the reference for
  the tolerance documentation.
