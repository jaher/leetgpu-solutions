# Roofline method — LeetGPU 147-solution dataset

Generated 2026-12-05 by round-17 of the efficiency pass. Companion file:
`roofline-dataset.csv` (147 rows, one per solution slug, alphabetical).

## GB10 roofs (as cited from GPU_TECHNIQUES.md)

| roof | value | used for |
|---|---|---|
| Memory (LPDDR5X unified) | **273 GB/s** | pct_mem for every row |
| FP32 vector | **31 TFLOPS** | pct_compute for fp32/CUDA-core rows |
| FP16/BF16 tensor, dense | 989 TFLOPS | referenced in notes for WMMA rows |
| FP8 tensor, dense | 1,979 TFLOPS | referenced in notes for fp8 rows |
| FP4 tensor, dense | **~500 TFLOPS** | referenced in notes for fp4 rows |

pct_mem = achieved_gbps / 273 * 100. pct_compute = achieved_gflops / 31000 * 100.
Where a row is tensor-core, the note also states the FP4/FP16/FP8 tensor-roof
headroom (these GPU-core implementations sit far below the tensor roofs —
the kernels are CUDA-core paths with tensor fragments, not full tensor
pipelines).

## FLOPs formulas (per category; stated per row in `note`)

- **elementwise**: ~1 op/elt for a single arithmetic result (relu, add,
  copy); k ops/elt for k-term kernels (gelu ~4, categorical blend ~5).
- **reductions / dot**: 2 ops/elt (mul + add) or 1 op/elt (pure add scans);
  MSE = 3 ops/elt (sub, square, acc).
- **matmul**: 2*M*N*K (multiply-add), x batch for batched forms. LoRA adds
  the two low-rank GEMMs separately.
- **convolution**: 2 * out_elems * k_kernel_products (1d: k; 2d: kh*kw;
  3d: kd*kh*kw; depthwise divides by channels).
- **attention**: ~4*B*H*S^2*d (QK^T = 2*S^2*d per head, PV = 2*S^2*d per
  head); causal halves it; differential doubles it; linear-attention uses
  its own 2*B*S*D*d form.
- **FFT**: ~5*N*log2(N) per transform (Cooley-Tukey standard estimate);
  2D = 2 transforms (rows + columns via transpose).
- **sorting**: N*log2(N) comparison/positions convention — radix passes are
  counted as N per pass x passes (8 for 32-bit LSD).
- **hash/chain problems** (rainbow-table): no FLOPs derivable — the work is
  hash invocations, not arithmetic; flops/ai/gflops left blank.
- **serial-scan problems** (kimi-delta, mamba2, linear-recurrence,
  ssm-selective-scan): FLOPs derivable but the binding constraint is the
  dependent-step chain (latency), so they are classed latency-bound.

## Bytes (DRAM first-touch traffic)

input streams read once + output streams written once, at the element width
(fp32 = 4 B, fp16 = 2 B, int8 = 1 B, fp4 = 0.5 B). L2-served re-reads (K/V
tiles, broadcast operands, transposed staging) are NOT counted — the column
is the DRAM floor. Workspaces that stay resident across calls (the cached
scratch buffers shipped in rounds 1-16) are excluded. Copies that ARE the
task (D2D input copy for out-of-place transforms) are counted.

## blank AI / blank derived fields

`ai` is blank where flops or bytes is blank: rainbow-table (hash chain —
no arithmetic), and the four fields stay blank rather than inventing a
number. `achieved_gbps`/`achieved_gflops` are filled from the recorded
rate when a transcript/bench reports one directly (preferred); otherwise
derived from flops-or-bytes / measured_ms. When both a recorded rate and a
derived rate exist they agreed within ~20% except where noted (softmax's
106% pct_mem is L2-warm over the 500K footprint; monte-carlo 277 GB/s and
count-* 265-268 GB/s are similarly L2-warm).

## measured_ms provenance (priority order)

1. round-0{1..5}-results.md recorded values (most recent win shipped).
2. `sweep-verdicts.md` per-round bench numbers.
3. `solutions/<slug>/transcript.md` bench sections.
4. EFFICIENCY_PASS.md notes (fallback).

## summary statistics

Counts per category (147 rows):

| category | count |
|---|---|
| memory-bound | 77 |
| compute-bound | 46 |
| mixed | 10 |
| latency-bound | 8 |
| tensor-core | 6 |

Median pct-of-roof by group:

- **memory-bound group (69 rows with a recorded GB/s)**: median pct_mem
  **85.0%** — most sit at or near the 273 GB/s DRAM wall (the efficiency
  pass confirmed 26 of them as NO-GO at the wall). The outliers above 100%
  (softmax 106%, monte-carlo 102%, count-family ~97%) are L2-warm bench
  loops over footprints that fit the ~50 MB L2.
- **compute-bound group (41 rows with a recorded GFLOPS)**: median
  pct_compute **6.4%** of the 31 TFLOPS fp32 vector roof. The fp32
  CUDA-core regblocks reach 6-13 TFLOPS (20-42%); the tensor-core fragment
  rows reach 8-22 TFLOPS (26-71% of the fp32 vector roof, but only
  0.2-1.7% of their nominal tensor roofs — the gap is the CUDA-core
  fragment path, not a full tensor pipeline). The low median is pulled by
  the latency-bound-in-disguise rows (launch-bound elementwise at small N,
  serial recurrences classed compute-bound by their arithmetic).
- **latency-bound group (8 rows)**: pct metrics are not meaningful — the
  binding constraint is the dependent-step chain (serial scans, recurrences)
  or the single-block serialization (top-p sort+cumsum), not throughput.
- **mixed group (10 rows)**: attention+GEMM stacks; neither roof binds
  alone (kernel-boundary latencies and per-launch overheads dominate).
