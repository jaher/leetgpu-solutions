# matrix-multiplication — PyTorch transcript

## Goal

LeetGPU #2 (easy), phase 2, pure-torch path: `C(M,K) = A(M,N) @ B(N,K)`
fp32 on the GB10; `solve(a, b, c, m, n, k)` fills the pre-allocated `c`
via `out=`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, uv CPython 3.11.18
at /tmp/p2env, capability (12,1)).

## Design

One line: `torch.matmul(a, b, out=c)` — dispatches to cuBLAS fp32 GEMM,
which on sm_121 runs the ieee-equivalent CUDA-core or split-precision
path that meets the 1e-4 tolerance. `out=` fills the caller's buffer with
no allocation, matching the CUDA solve contract.

## Development

Single pass — the op is a library call. No variants: a hand-rolled torch
GEMM (broadcast-mul + sum) would be orders of magnitude slower and
numerically worse.

## Verification

`python3 harness/test_phase2.py pytorch matrix-multiplication` → PASS
(13 cases incl. the 8192×6144×4096 perf shape, atol=rtol=1e-4).

## Benchmarks (GB10, sm_121; 8192×6144×4096 fp32, 20-run mean)

| variant | time | throughput |
|---|---|---|
| torch.matmul(out=) | 26.9 ms | 15.4 TFLOPS |
| triton 64×256×32 ieee | 31.7 ms | 13.0 TFLOPS |
| triton 64×256×32 tf32 (fails tol) | 16.4 ms | 25.1 TFLOPS |

cuBLAS's fp32 GEMM is the tolerance-respecting ceiling on this hardware.

## Teaching pass

- `torch.matmul(a, b, out=c)` is the exact analog of the C signature
  `solve(const float* A, const float* B, float* C, ...)` — the out= form
  is the whole solution.
- Upstream's axis naming (N = contraction, K = output width) is opposite
  to BLAS convention — torch handles it transparently; only hand-written
  index math needs the reminder.
- tf32 is NOT the default inside cuBLAS fp32 matmul (unlike triton's
  tl.dot): torch keeps full fp32 unless `torch.backends.cuda.matmul.allow_tf32`
  is enabled — a deliberate safety default.
