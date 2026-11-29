# 1d-convolution — Triton transcript

## Goal

LeetGPU #9 (easy), phase 2, Triton path: cross-correlation with VALID
padding, `out[i] = Σ_j in[i+j]·k[j]`, output size `input_size −
kernel_size + 1`. Perf shape: input 1.5M, kernel 2047 (~3.07 GMAC).
atol=rtol=1e-4.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per BLOCK outputs; the k-loop runs over the kernel size in
BK chunks, each chunk loading a (BLOCK, BK) input-window tile via
`x[offs + rk]` (overlapping rows — each input element is read K times,
which L2 absorbs for the small kernel) and reducing `w * kv` along
axis 1 into a (BLOCK,) fp32 accumulator. Runtime `k_size` (up to 2047)
with a masked tail.

## Development

Config sweep at the perf shape: BLOCK=64/BK=32: 4.03 ms (1.53 TF);
BLOCK=128: 3.30 ms; BLOCK=512/BK=32 w4: **2.05 ms (2.99 TF)** ←
winner; BLOCK=1024 w8: 2.29 ms; BK=64 variants lose (register pressure);
BLOCK=32 catastrophic (11 ms). No correctness iterations (plain
multiply-accumulate, no tl.dot needed — the reduction is per-output,
not a GEMM).

## Verification

`python3 harness/test_phase2.py triton 1d-convolution` → PASS (5 cases:
the statement's [1..5]×[1,0,−1], N=K=1, random 64×7, 517×16, and the
1.5M×2047 perf shape, 1e-4 vs F.conv1d).

## Benchmarks (GB10, sm_121; input 1.5M, kernel 2047, 10-run mean)

| variant | time | throughput |
|---|---|---|
| triton BLOCK=512 BK=32 w4 | 2.049 ms | 2.99 TFLOPS |
| triton BLOCK=512 BK=32 w8 | 2.449 ms | 2.50 TFLOPS |
| triton BLOCK=64 BK=32 w4 (first) | 4.003 ms | 1.53 TFLOPS |
| F.conv1d (cuDNN/cuBLAS) | 23.05 ms | 0.27 TFLOPS |

The library conv1d treats this as an im2col GEMM with a 2047-column
matrix — catastrophic for a 1-channel 1-D case. The custom kernel is
8.5× faster.

## Teaching pass

- 1-D convolution with a large kernel is NOT a GEMM-shaped problem for
  the library: F.conv1d's im2col path collapses; a direct
  multiply-accumulate kernel wins 8.5×.
- The (BLOCK, BK) window tile reuses each kernel element across BLOCK
  outputs and each input element across the BK columns — the overlap
  makes the read amplification an L2 problem, not a DRAM one.
- BLOCK sizing dominates (512 vs 64 = 2×): enough programs to fill the
  SMs, enough rows per program for load reuse.
