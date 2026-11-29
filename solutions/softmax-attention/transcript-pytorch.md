# softmax-attention — PyTorch transcript

## Goal

LeetGPU #6 (medium), phase 2, pure-torch path: single-head fp32
attention on the GB10; `solve(q, k, v, out, m, n, d)` fills `out`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference chain: `matmul(q, k.t())/√d` → `softmax(dim=1)` →
`matmul(attn, v, out=out)` (the final matmul has out=).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch softmax-attention` → PASS (4
cases, 1e-4).

## Benchmarks (GB10, sm_121; M=512, N=256, d=128, 50-run mean)

| variant | time |
|---|---|
| pytorch chain — kept | 0.0259 ms |
| triton flash 32×32×128 s3 | 0.0476 ms |

## Teaching pass

- At M=512/N=256 the attention matrix is only 512 KB — cuBLAS's GEMMs
  + fused softmax win; flash kernels pay off when the (M, N) matrix
  stops fitting cache.
