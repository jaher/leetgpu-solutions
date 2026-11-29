# gemm — PyTorch transcript

## Goal

LeetGPU #22 (medium), phase 2, pure-torch path: fp16 GEMM with alpha/
beta epilogue on the GB10; `solve(a, b, c, m, n, k, alpha, beta)`
updates `c` in place. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`res = alpha * (a.float() @ b.float()) + beta * c.float(); c.copy_
(res.half())` — the reference's exact arithmetic (fp32 upcast, fp32
matmul, epilogue, fp16 round-trip).

## Development

Single pass. The faster native-fp16 variant (0.119 ms: fp16 matmul +
fp32 epilogue) measured 2.1× faster while passing the same tolerance —
recorded but the kept path mirrors the reference bit-for-bit in spirit.

## Verification

`python3 harness/test_phase2.py pytorch gemm` → PASS (5 cases, 0.05).

## Benchmarks (GB10, sm_121; 1024³ fp16, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton 128×64×64 fp16 | 0.036 ms | 59.6 TFLOPS |
| pytorch fp16 matmul + fp32 epilogue | 0.119 ms | 18.1 TFLOPS |
| pytorch .float() path — kept | 0.253 ms | 8.5 TFLOPS |
| addmm fp32 | 0.275 ms | 7.8 TFLOPS |

## Teaching pass

- torch.matmul on fp16 inputs dispatches to tensor cores with fp16
  accumulate (or fp32) — but the .float() upcast path is 3× slower
  than the native fp16 matmul; the reference's upcast is for numerics
  documentation, not a perf prescription.
- addmm fuses the epilogue but still pays the fp32 upcast cost.
