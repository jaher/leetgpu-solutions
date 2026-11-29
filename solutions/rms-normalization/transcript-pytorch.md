# rms-normalization — PyTorch transcript

## Goal

LeetGPU #50 (medium), phase 2, pure-torch path: global 1-D RMSNorm on
the GB10; `solve(inp, gamma, beta, out, n, eps)` fills `out`. No custom
CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`rms = sqrt(mean(inp*inp) + eps)` then
`torch.mul(inp, gamma/rms, out=out)` + `out.add_(beta)` — the scalar
fold makes the normalize a mad.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch rms-normalization` → PASS (7
cases, 1e-5).

## Benchmarks (GB10, sm_121; N=100k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton 3-kernel | 0.0253 ms | 32 GB/s |
| pytorch composed — kept | 0.0304 ms | 26 GB/s |

## Teaching pass

- Same scalar-fold trick: `gamma/rms` precomputed on the host (scalar
  sync) keeps the device pass to mul+add.
