# rope-embedding — PyTorch transcript

## Goal

LeetGPU #61 (medium), phase 2, pure-torch path: rotate-half RoPE on the
GB10; `solve(q, cos, sin, out, m, d)` fills `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Half-split algebra written as two slice assignments (no cat, no
intermediate rotated tensor):
`out[:, :H] = x1*cos[:, :H] − x2*sin[:, :H]`;
`out[:, H:] = x2*cos[:, H:] + x1*sin[:, H:]`.

## Development

Single pass — verified against the reference's cat-based form via the
harness.

## Verification

`python3 harness/test_phase2.py pytorch rope-embedding` → PASS (4
cases, 1e-4).

## Benchmarks (GB10, sm_121; M=1M, D=128, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BM32×BH64 tile | 9.484 ms | 226 GB/s |
| pytorch half-split — kept | 26.275 ms | 82 GB/s |
| reference cat-based | 33.863 ms | 63 GB/s |

## Teaching pass

- The slice-pair algebra avoids the cat entirely — 1.3× the reference
  form, both still far from the fused kernel (4 slice intermediates
  each).
