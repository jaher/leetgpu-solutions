# simple-inference — Triton transcript

## Goal

LeetGPU #41 (easy), phase 2, Triton path: `out = model(input)` for an
nn.Linear on the GB10 (sm_121). The solution extracts the module's
parameters and runs the GEMM. Perf shape: Linear(512, 256) at batch
1000. atol=rtol=1e-5.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

GEMM with transposed weights: `out = x @ W.T + b`, one program per
(BM, BN) output tile, ieee `tl.dot` (the tf32 default breaks 1e-5 at
K=512 the same way it broke the matmul at K=6144), HAS_BIAS constexpr
for the bias-free test case. W is (out_f, in_f) row-major; the kernel
loads W.T tiles by indexing `w[rn*K + rk]` and letting the (rk, rn)
pointer layout do the transpose.

## Development

Config sweep at the perf shape (batch 1000, 512→256):
32×32×32: 0.103 ms (2.54 TF); 64×64×32: 0.068 ms; 64×128×32 w4 s3:
**0.0515 ms (5.09 TF)** ← winner; 128×64×32: 0.0536 ms; 128×128×32 w8:
0.086 ms. No correctness iterations (ieee from the start — the matmul
lesson held).

## Verification

`python3 harness/test_phase2.py triton simple-inference` → PASS (7
cases: the statement's fixed-weight example, bias-free, 1→1, batched,
20→1, and the 1000×512→256 perf shape, 1e-5 tolerance vs `model(inp)`).

## Benchmarks (GB10, sm_121; batch 1000, 512→256, 50-run mean)

| variant | time | throughput |
|---|---|---|
| F.linear (cuBLAS, allocates) | 0.0329 ms | 7.96 TFLOPS |
| pytorch linear + copy_ | 0.0372 ms | 7.05 TFLOPS |
| triton 64×128×32 ieee | 0.0515 ms | 5.09 TFLOPS |
| triton 32×32×32 (first) | 0.1030 ms | 2.54 TFLOPS |

cuBLAS's skinny-M GEMM kernel wins on this launch-bound shape; the
Triton ieee path is the best custom kernel of the sweep.

## Teaching pass

- nn.Linear IS a GEMM with W transposed — `(out_f, in_f)` row-major
  storage means the K-contiguous axis is W's input axis; getting this
  backwards computes `x @ W` (the classic bug, caught by non-square
  shapes).
- `HAS_BIAS` as a constexpr specializes the bias-free model without a
  runtime branch (upstream tests bias=False).
- At 131 MFLOP the whole op is ~35 µs — launch-bound territory where
  tile tuning moves tens of percent but cuBLAS's fused epilogue wins.
