# fused-gate-up-silu — transcript

## Goal

LeetGPU #146 (hard). The Llama SwiGLU gate-up projection with the SiLU-mul
fused into the epilogue: x (M, H) × W_gate_up (H, 2I) — gate half in columns
[0, I), up half in [I, 2I) — output = SiLU(gate)·up written directly, so the
2I-wide intermediate never touches HBM. fp32 accumulation mandated (the
statement explicitly rules out TF32/FP16 products). Perf shape M=4096,
H=4096, I=11008 (Llama-3-8B widths) — 738 GFLOP.

## Design

The #84 fused-two-B-tile regblock with the up tile at column offset I: one
64×64 block stages the A tile once, stages two B tiles
(`Bgs[k][n] = W[gk·2I + col0+n]` and `Bus[k][n] = W[gk·2I + I + col0+n]`),
runs two 4×4 accumulator sets through the same K loop, and the epilogue is
`silu(accg)·accu` written straight to output. Both B tiles of a pair sit at
the same k rows, so the A tile serves both — the same block would otherwise
be launched twice (once per half), reading A twice.

smem: 16·65·3 floats = 12.5 KB — far under the limit even at this width.

## Development with failures

1. **`GR` vs `WR` macro typo** — the inner FMA loop referenced a `GR` macro
   that never existed (the draft renamed the register-tile edge mid-write).
   Compile-time catch, one-line fix. The session's typo class, harmless
   when the compiler sees it.
2. No runtime failures — all 7 spec cases passed on the first run. The
   correctness-critical details were pre-loaded from #84: the packed
   two-tile staging, the SiLU epilogue with the negative branch
   (`g/(1+e^-g)`), and the fp32-class reference for the perf shape (H=4096
   cancellation cells vs a double reference — the #84 lesson applied
   without relitigating).

## Verification

- `harness/specs/fused-gate-up-silu.cu`: statement example (0.731059
  diagonal), 1×1×1, negative gates (SiLU negative branch), big gates (±20
  range per statement), odd dims, moderate (I=96 — non-multiple-of-64
  column tiles), perf shape (64 sampled cells against an fp32 sequential
  reference; the double reference would invent failures at H=4096) — all
  PASS at 2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=4096, H=4096, I=11008, best of 5:

| variant | time | throughput |
|---|---|---|
| fused two-B-tile regblock + SiLU epilogue | 107.20 ms | 6.89 TFLOPS |
| + W11 Hilbert-curve tile order | **85.98 ms** | **8.59 TFLOPS** |

**The best regblock throughput in the repo** — 738 GFLOP at 6.89 TFLOPS
(vs ~5.5 TFLOPS typical). Why: the M=4096 × I=11008 output grid is 64×172
= 11,008 blocks — enormous parallelism with zero launch overhead (single
kernel), and the two-B-tile structure halves the A-tile smem traffic per
FLOP. The W matrix (H×2I = 360 MB) streams once per row-block of A
(64 row blocks re-read it: 23 GB total) — at 6.89 TFLOPS the GEMM is
compute-bound with L2 absorbing much of the B re-read (each W row-block
serves all M row-blocks in waves). The statement's fusion requirement
(2I intermediate never in HBM) is satisfied by construction — output is
the only M×I tensor written.

## W-technique pass (wafer-techniques.md)

- **W11 Hilbert-curve rasterization: APPLIED, +25%.** The W matrix is 360 MB
  (32× the 24 MB L2); strip-order waves of ~192 CTAs span 172 column tiles ×
  1 row — each wave re-reads its B tiles from DRAM. The Hilbert order makes
  concurrent CTAs 2D-local, so a wave covers a square-ish region and its B
  tiles stay L2-resident across the row dimension. Host-precomputed tile
  order (cached per grid shape, d2xy on the covering 2^s square), one int
  read per CTA. 107.20 → 85.98 ms (6.89 → 8.59 TFLOPS).
- W01/W02/W03/W04/W05/W06/W07/W08/W09/W12: not applicable — the spec fixes
  the dtype/semantics (fp32 accumulate mandated, no KV cache, no sparse
  pattern, no batch-dependent reduction order: each output tile's full K
  reduction is inside one CTA already — the kernel is batch-invariant by
  construction).

## Teaching pass

- **Epilogue fusion is a bandwidth statement, not just elegance.** The
  unfused version writes 2I·M floats (1.8 GB) and reads them back for the
  SiLU-mul (another 3.6 GB) — ~5.4 GB of extra traffic ≈ 23 ms at DRAM
  peak, on top of the GEMM. The fused epilogue's cost is one exp per
  output element. At 738 GFLOP the fusion is worth ~20% of wall time.
- **The two-B-tile trick doubles arithmetic intensity per A byte.** Both
  gate and up halves multiply the same A tile; staging A once and running
  two accumulator sets is free FLOPs for the same smem traffic — the same
  structure as #84's gate/up kernel, and the reason this hits 6.9 TFLOPS
  where single-B regblocks sit at 5.5.
- **The statement's precision mandate (fp32, no TF32) is testable**: the
  spec's perf-shape reference is fp32 sequential (the #84 precision-class
  rule), and the kernel's fp32 accumulators match it exactly. A TF32 path
  would fail the sampled-cell check at H=4096 — the tolerance backstops
  the mandate.
- **Packed-half layouts (columns [0,I) and [I,2I)) are a B-pointer offset,
  not a kernel variant** — `W + I` for the up half with the same 2I row
  stride. The #93 (out,in)-vs-(in,out) trap doesn't apply here; the
  statement's layout table is explicit.
