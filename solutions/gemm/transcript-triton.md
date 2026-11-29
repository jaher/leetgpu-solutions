# gemm — Triton transcript

## Goal

LeetGPU #22 (medium), phase 2, Triton path: fp16 GEMM with fp32
accumulate — `C = alpha·(A@B) + beta·C_in`, all fp16 in/out (BLAS
naming: A (M,K) @ B (K,N)). atol=rtol=0.05. Perf 1024³.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Standard Triton GEMM on fp16 inputs: `tl.dot` accumulates fp32 (tensor
cores), the epilogue reads C (fp16→fp32), applies alpha/beta, stores
fp16. **No input_precision needed**: fp16 inputs already carry 10-bit
mantissas, and the 0.05 tolerance is generous — the tf32 trap from the
fp32 matmul problem does not apply here.

## Development

Config sweep at 1024³: 64×64×32: 52.1 TF; 128×128×32 w8: 51.5; 128×256×64
w8: 54.0; 128×64×64 w4 s3: **59.6 TFLOPS** ← winner; 64×128×64: 47.4.
One spec bug fixed on my side: the first draft's check used the MUTATED
C for the beta term (solve had already overwritten it) — snapshot the
original C at case construction (the reverse-array pattern).

## Verification

`python3 harness/test_phase2.py triton gemm` → PASS (5 cases incl.
1024³, 0.05 tolerance vs the fp32-upcast reference).

## Benchmarks (GB10, sm_121; 1024³ fp16, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton 128×64×64 w4 s3 | 0.036 ms | 59.6 TFLOPS |
| triton 128×256×64 w8 | 0.040 ms | 54.0 TFLOPS |
| triton 64×64×32 (first) | 0.041 ms | 52.3 TFLOPS |
| pytorch fp16-matmul + fp32 epilogue | 0.119 ms | 18.1 TFLOPS |
| pytorch .float() upcast path | 0.253 ms | 8.5 TFLOPS |

The fp16 tensor-core path is 7× the fp32-upcast library path — this is
the problem where tensor cores ARE the answer (M27's lesson in its
normal direction).

## Teaching pass

- fp16 GEMM wants fp16 inputs straight into tl.dot — the fp32 upcast
  (reference_impl's `.to(torch.float32)`) exists for reference clarity,
  not speed; the fp32 ACCUMULATOR inside tl.dot matches the numerics.
- 0.05 tolerance absorbs fp16 output rounding (5e-3 relative) with
  room for accumulation-order noise.
- 59.6 TFLOPS on sm_121 CUDA-core-free fp16 tensor cores — the GB10's
  fp16 path is ~9× its fp32 path (6.3 TFLOPS in the phase-1 matmul).
