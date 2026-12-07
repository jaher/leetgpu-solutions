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

## Round 18 — 3xTF32 tensorization (2026-12-07, WIN-SHIPPED)

Tensorized the gate-up GEMM with the matrix-multiplication mma.sync 3xTF32
scheme. Baseline (CUDA-core two-B-tile regblock + Hilbert): **83.8-83.9 ms /
8.8 TFLOPS** under flock, best of 5, nvcc -O2 -arch=sm_121. Shipped:
**54.7 ms / 13.50 TFLOPS (1.53x, -34.8%)**.

**Tolerance gate first (rule 1).** The statement bans plain TF32/FP16
products; the probes made it precise:
- Scalar tf32 emulation (cvt.rna.tf32 both operands) vs the fp64 reference:
  the perf-shape data (nds(0,0.03) — gates only ±0.2) passes with err/tol
  0.000 at 3 seeds, BUT the harness's small-H cases FAIL: neg-gate (H=8)
  err/tol 1.39-1.71, big-gates (H=16) 1.14-2.37. The failing cells are
  near-cancellation UP-dot values (|u| ≈ 0.008) amplified by silu(gate):
  tf32's sqrt(H)·|xw|·2^-11 truncation noise lands directly on the 2e-3
  absolute floor. This is the statement's "exceed the tolerance" made
  concrete — and it is NOT about the ±20 gates, it is about cancellation
  cells at small H.
- 3xTF32 (Ah·Bh + Ah·Bl + Al·Bh, ~2^-21 per product): err/tol 0.000 on ALL
  six spec-case shapes (full-cell sweeps, emulated) and the perf shape at 3
  seeds vs the fp32-sequential reference (the harness's perf-shape class).
  No shape dispatch — 3xTF32 everywhere.
- A 2-pass variant (Ah·(Bh+Bl), B-exact) was analyzed and rejected without
  code: the residual Al·B error keeps the same 2^-11 order on the A side —
  a 2x error cut where ~100x is needed.

**Design** (solution_sm121.cu; sm_90/sm_100 keep the CUDA-core regblock in
solution_common.cuh — mma.sync tf32 PTX is ptxas-rejected on sm_90 per the
matrix-multiplication probes, and no H100/B200 is available to tune a WMMA
variant): 128x64 output tile, 256 threads (8 warps, one 16-row band each,
8 m16n8 fragments), TWO accumulator sets (gate, up) sharing the same A
fragments — the #84 two-B-tile trick at fragment level; 6 mma per fragment
per k8-chunk (3 passes x 2 sets). BK=32 k-block, 2-stage cp.async pipeline
(3 stages need 104 KB > the GB10's 99 KB optin cap at this tile), A
XOR-swizzled in-row, B tiles +8 padded (72*4 = 288 = 18*16, 16B-aligned),
Hilbert tile rasterization (host-precomputed, same d2xy as the regblock).
Correction accumulators merge ONCE per k-block (the T52 trap); the A hi/lo
split is NOT hoisted across fragments (measured 55.0 no-hoist vs 55.5 hoist
— the compiler schedules the cvts, the hoist's 32 registers cost more).
The 3xTF32 correction term Al·Bgl/Al·Bul is dropped (2^-22, standard).

**Measured variants (all under flock, best of 5, spec-verified before bench):**

| variant | ms | TFLOPS |
|---|---|---|
| baseline regblock + Hilbert (shipped pre-round-18) | 83.8-83.9 | 8.81 |
| tf32 WMMA m16n16k8, 64x64 (plain tf32, fails neg-gate/big-gates) | — | (correct on perf shape only) |
| 3xTF32 mma.sync 64x64, 128 threads, 3-stage, no Hilbert | 91.8 | 8.05 |
| — same, plain-tf32 single-pass probe (isolates the 3-pass tax) | 91.1 | 8.11 |
| 3xTF32 64x64, 256 threads (warp-pair row bands), 3-stage, no Hilbert | 91.9 | 8.04 |
| 3xTF32 64x64, 128 threads, 3-stage, + Hilbert | 65.9 | 11.20 |
| 3xTF32 64x64, 256 threads, 3-stage, + Hilbert | 56.9 | 12.99 |
| **3xTF32 128x64, 256 threads, 2-stage, + Hilbert (SHIPPED)** | **54.7-55.5** | **13.3-13.5** |
| — same, A-split hoisted across fragments | 55.5 | 13.32 |

Reading: the single-pass tf32 probe at 91.1 ms proved the 3-pass mma tax is
NOT the bottleneck at 64x64 — staging/sync overhead per k-block is, and the
tile-size bump (4x FLOPs per block at 128x64, half the A re-reads, 2 stages)
plus Hilbert recovered the full matrix-multiplication-class 13.3 TF rate.
Without Hilbert the tensor kernel sits at 8.05 TF — the curve matters MORE
here than on the regblock (8.8 TF there), because the 128-row tile halves
the wave count over W.

Verification: harness/test.sh all 7 cases PASS (example, 1x1x1, neg-gate,
big-gates, odd, moderate, perf-shape sampled cells); multiarch sm_90a/
sm_100a/sm_121 compile OK; tests/run_exercise.sh cuda:PASS triton:PASS
pytorch:PASS (mojo leg platform-blocked — no mojo binary in this container,
the pre-existing /tmp/p2env gap noted in EFFICIENCY_PASS.md; no mojo file
touched). Bench 54.717 ms best of 5 (13.50 TFLOPS), -34.8% vs baseline.
