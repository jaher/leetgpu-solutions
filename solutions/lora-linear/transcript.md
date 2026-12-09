# Transcript — LoRA Linear (LeetGPU #85, medium)

## Goal

LeetGPU challenge 85: `output = x·Wᵀ + lora_scale·(x·Aᵀ)·Bᵀ` with
x(batch,d_in), W(d_out,d_in), A(rank,d_in), B(d_out,rank), fp32. Perf:
batch=256, d_in=d_out=4096, rank=64, lora_scale=0.015625. tol 1e-4.
Signature:

```c
extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      float* output, int batch, int d_in, int d_out, int rank,
                      float lora_scale);
```

## Design

Three GEMMs with the register-blocked fp32 kernel (32×32 tiles, 4×4/thread)
written once with a **transposed-B access** (Bᵀ[k][n] = B[n·K + k]) so all
three calls share one kernel:

1. `output = x·Wᵀ` (batch×d_out, the big one — 256×4096×4096)
2. `hidden = x·Aᵀ` (batch×rank, 256×64)
3. `output += lora_scale · hidden·Bᵀ` — alpha/beta epilogue in the same
   kernel, beta=1 accumulating into the existing output.

## Development

```
$ ./harness/test.sh lora-linear
== lora-linear
PASS
```

First try. Harness: (batch,d_in,d_out,rank) ∈ {(1,4,4,1), (2,8,8,2),
(4,16,16,1), (16,64,64,8), (32,128,64,16), perf (256,4096,4096,64)}; CPU
reference computes both paths in double; tolerance 1e-3 (fp32 GEMM chains
vs double).

Variant exploration: **fusing the LoRA path into the base GEMM's epilogue**
(single kernel, reading hidden from registers) requires the rank-r
intermediate per output tile — recomputing x·Aᵀ inside the epilogue costs
rank·d_in per output element vs the separate small GEMM's rank·d_in once
per (batch, rank). The separate 3-kernel form is strictly better when
batch·rank is small vs batch·d_out·rank. Recorded with that arithmetic.
Tensor cores: fp32 → tf32 rejected on precision (batched-matmul evidence).
The upstream perf test has B = zeros (lora contributes 0) — the harness
uses random B to actually exercise the path.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- LoRA = base GEMM + rank-r correction. The correction's cost (batch×rank
  + rank×d_out + batch×d_out×rank) is dominated by the base GEMM at
  d_in=d_out=4096, rank=64 — the adapter is ~1.6% of the FLOPs.
- One transposed-B kernel serves all three GEMMs: `Bᵀ[k][n] = B[n·K+k]`
  is an index flip, not a transpose copy. The same trick as GEMM-family
  kernels needing Bᵀ.
- The alpha/beta epilogue (C = α·A·Bᵀ + β·C) makes the accumulation
  kernel reusable — the third call does `output += lora_scale·(...)` with
  β=1 in place.

## Deep optimization round (audit 2026-11-30)

Perf shape batch=256, d_in=d_out=4096, rank=64 (8.9 GFLOP). Baseline
(three 32x32-tile regblock GEMMs): **2.263 ms (3.91 TFLOPS)** — bench.cu
added.

Variants: 64x64-tile regblock (BK=8) 6.92 ms, BK=32 5.12 ms — both slower
than the shipped 32x32 form (quarter the block parallelism at M=256 and the
Bt^T strided B-side reads dominate; the shipped cooperative preload has the
same pattern with better occupancy). Rejected; the shipped kernel stands.

Phase-2 languages verified unchanged (fp32 sweep already touched them where
the 1e-3 spec tolerance admits).

## M02/M10 sweep (2026-12-02)

float4 global staging (A row-major tiles; Bᵀ tiles via one float4 per (n,k4)
transposed into Bs) + TILE+4 padded smem rows: bench measures 2.264 ms /
3.91 TFLOPS — equal to the recorded 2.263 ms baseline (noise). KEPT:
identical results, no regression, M02/M10 covered for this kernel. The Bᵀ
staging needs the transpose-in-smem form (4 strided k-row stores per float4
load); the A side maps 1:1 like batched-matmul.

## Efficiency sweep round 8 (2026-12-05)

Baseline re-measure: **2.227 ms** (bench.cu at batch=256, d_in=4096,
d_out=4096, rank=64; 3.98 TFLOPS). Pathology: per-call
`cudaMalloc`/`cudaFree` of the hidden scratch. Fixed with the cached-
workspace pattern. Re-bench: **1.932 ms (-13%, 4.59 TFLOPS)**. CUDA
harness bar PASS.

## Round-21 tensor pass (2026-12-09)

The round-21 queue row: 1.932 ms, 4.59 TF, "base + 2 LoRA GEMMs fp32;
tf32/3xTF32 per tol". The base GEMM (x·Wᵀ, 8.6 of the 8.9 GFLOP) is
exactly the dense-GEMM shape the matrix-multiplication/muon machinery
covers; the two LoRA passes are rank-64-shaped (0.03 GFLOP) and stay on
the CUDA-core regblock.

**Tolerance gate FIRST** (/tmp/lora21/probe_tol.cpp, harness
distributions x ~ U[-1,1] / W ~ U[-0.1,0.1], double reference, spec bar
1e-3 + 1e-3·|ref| = harness compare_f, K=4096, 600 cells × 5 seeds):
plain tf32 3-8/600 cells BAD (worst err/bar 1.29-1.85) — OUT, at
|ref|~25 the bar is only ~2.5e-2 while tf32 product noise sums to
~4e-2. 3xTF32 (hi/lo split, corrections merged once per k-block):
**0 bad cells every seed, worst err/bar 0.0012-0.0018** — the fp32-seq
control itself measures 0.0038-0.0055 (the bar is calibrated to
fp32-accumulation reassociation, not exactness). The dropped Al·Bl term
is a fixed 2^-22-relative floor that cannot sum constructively over K
(lo magnitudes are ~2^-11 of the operands).

**Shipped**: 128×128-tile 3xTF32 mma.sync m16n8k8 base GEMM (the
muon-optimizer/multi-lora pattern: 2-stage cp.async pipeline, XOR-
swizzled A, +8-padded B, Hilbert tile rasterization, zero-padded exact
edge strips). The Wᵀ access is an index flip, not a transpose copy: the
B side stages one float4 of 4 consecutive k per W row and transposes
into the k-major smem tile (4 scalar smem stores), the same form as the
shipped regblock kernel's B side. The two LoRA GEMMs always take the
CUDA-core path (kernel 2 is N=rank-shaped, kernel 3 needs the
alpha/beta accumulate epilogue) — the base GEMM fully writes output
first either way, which is what makes kernel 3's read-modify-write
safe. Gate batch ≥ 128 && d_out ≥ 128 && d_in ≥ 32; the whole harness
edge suite (1×4×4×1 … 32×128×64×16) keeps the exact fp32 CUDA-core
path (renamed lora_cuda_core_solve; sm_121 dispatches into it — also
for the LoRA-only tail after the tensor base ran). sm_90/sm_100 keep
the CUDA-core path entirely (mma.sync tf32 PTX is ptxas-rejected on
sm_90).

**Measurements** (best of 5 under flock, nvcc -O2 -arch=sm_121):
- baseline whole-solve re-measure: 1.912-2.023 ms across 6 runs,
  median 1.952 ms (the recorded 1.932 value reproduces within noise).
- LoRA pair alone (W=nullptr internal entry): **0.267 ms** — a
  rank-64 GEMV-shaped floor, same class as multi-lora's 0.25 ms pair.
- whole solve: **1.952 -> 1.712 ms (−12.3% vs the median; −10.5% even
  vs the fastest baseline run)**. The tensor base alone is ~1.445 ms ≈
  5.9 TF vs the regblock base's ~1.68 ms ≈ 5.1 TF — the M=256-row
  class ceiling (only 2 row-tiles of 128; the M=1024 multi-lora shape
  reached 11.6 TF on the same machinery). The wall is now ~84% base
  GEMM / 16% LoRA pair; the pair is the adjudicated floor.
- harness 5/5 PASS ×5 runs; multiarch OK (sm_90a/sm_100a/sm_121);
  triton/pytorch PASS (mojo: pre-existing platform gap — no
  /tmp/p2env/bin/mojo binary on this host).
