# batched-matrix-multiplication — PyTorch transcript

## Goal

LeetGPU #30 (medium), phase 2, pure-torch path: batched fp32 GEMM on
the GB10; `solve(a, b, c, batch, m, n, k)` fills `c`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`c.copy_(torch.bmm(a, b))` — cuBLAS batched GEMM.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch batched-matrix-multiplication`
→ PASS (5 cases, 1e-5).

## Benchmarks (GB10, sm_121; BATCH=32, 256³ fp32, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton ieee 64×64×32 | 0.090 ms | 11.9 TFLOPS |
| pytorch bmm — kept | 0.172 ms | 6.2 TFLOPS |

## Teaching pass

- cuBLAS's batched fp32 path is 2× off the custom ieee kernel at these
  shapes — one of the few cases where the custom kernel clearly wins
  in fp32.
