# fp16-batched-matmul — PyTorch transcript

## Goal

LeetGPU #57 (medium), phase 2, pure-torch path: batched fp16 GEMM on
the GB10; `solve(a, b, c, batch, m, n, k)` fills `c`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`c.copy_(torch.bmm(a.float(), b.float()).half())` — the reference's
fp32-upcast arithmetic.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch fp16-batched-matmul` → PASS (5
cases, 0.05).

## Benchmarks (GB10, sm_121; BATCH=32, 256³ fp16, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton 64×128×64 | 0.023 ms | 46.3 TFLOPS |
| torch.bmm fp16 native | 0.040 ms | 26.8 TFLOPS |
| pytorch .float() bmm — kept | 0.269 ms | 4.0 TFLOPS |

## Teaching pass

- The .float() upcast on a (32, 256, 256) tensor materializes 3 fp32
  copies — 11× the native bmm; the reference's upcast is documentation,
  not a perf prescription (same lesson as #22).
