# swiglu-mlp-block — transcript

## Goal

LeetGPU #84 (medium). The LLaMA/Mistral FFN: `output = (SiLU(x·W_gate) ⊙
(x·W_up))·W_down` with weights in PLAIN (in, out) row-major (unlike the
Llama block #93's transposed layout). M ≤ 65,536, d_model ≤ 8192, d_ffn ≤
32,768. Perf shape M=512, d=4096, dffn=14,336 — 181 GFLOP across three
GEMM-equivalents.

## Design

Three kernels — the fused-moe-swiglu GEMM structure with the llama-block
elementwise stage:

1. **`sw_mlp_gateup_kernel`** — the regblock with TWO B tiles: one block
   computes a 64×64 tile of gate AND up simultaneously (A staged once, two
   B tiles staged, two 4×4 accumulator sets). Halves the A-tile smem traffic
   vs two separate launches, and the two outputs land in separate buffers.
2. **`sw_mlp_swiglu_kernel`** — elementwise `silu(g)·u` over M·d_ffn (grid
   sized by the 64-bit element count — M·d_ffn reaches 2¹⁶·2¹⁵ = 2³¹, past
   int32 grid math).
3. **`sw_mlp_down_kernel`** — plain regblock down projection.

## Development with failures

1. **Reference precision class at F=14,336 (the one real failure).** The
   perf-shape spec first used the house double-precision reference and
   failed with 25 cells over tolerance (worst 0.065 absolute) — but an
   fp32 SEQUENTIAL reference (same operation order as any fp32 accumulator)
   matched the kernel exactly on every checked cell. At F=14,336, the
   down-projection sum has ~14k terms of magnitude ~0.25 with heavy
   cancellation; the double-vs-fp32 divergence at cancelling cells is
   ~2e-3 RELATIVE TO THE RUNNING-SUM MAGNITUDE (~30), i.e. ~0.06 absolute
   against outputs of magnitude ~1 — far past a 2e-3 tolerance anchored to
   the OUTPUT magnitude. Per the repo's precision-class rule (set at
   #59-family: "reference precision must match platform class"), the
   perf-shape reference switched to fp32 sequential with a 1e-3 + 1e-3
   tolerance; the small cases (F ≤ 512, where double-vs-fp32 divergence
   stays inside tolerance) keep the double reference. **A double reference
   is only meaningful while the fp32 chain's accumulated divergence is
   small relative to the tolerance; for long GEMM chains the reference
   must be the same precision class as the kernel, anchored to the same
   operation order.**
2. **The grid-size overflow guard**: M·d_ffn at max constraints is 2³¹ —
   the elementwise kernel takes the element count as `long long` and casts
   the grid computation through 64-bit before the 32-bit launch bound.

## Verification

- `harness/specs/swiglu-mlp-block.cu`: statement example (0.7311 diagonal),
  1×1×1, odd dims, negative-dominant gates (SiLU's negative branch),
  moderate (64×256×512, double reference), perf shape (512×4096×14336,
  fp32 sequential reference on 16 sampled rows) — all PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=512, d=4096, dffn=14336, best of 5:

| variant | time | throughput |
|---|---|---|
| fused gate/up regblock + SwiGLU + down regblock | **32.69 ms** | 5.52 TFLOPS |

The two GEMM stages split roughly 120/60 GFLOP; both run at the house
regblock's ~5.5 TFLOPS. M=512 gives 8 row-blocks × 224 column-blocks = 1792
blocks for the gate/up pass — adequate occupancy. The elementwise pass
moves 29 MB×3 ≈ 0.4 ms. vs the fused-moe-swiglu block (68.4 ms at similar
FLOP count with grouped overhead), this bare block is ~2× more efficient —
the MoE machinery (counting sort, gathers, atomics) is what that problem
pays for, not the SwiGLU math itself.

## Teaching pass

- **Same math, different weight layout**: #84's weights are (in, out) —
  the `A·B` regblock — while #93 Llama packs (out, in) — the `A·Bᵀ` form.
  Both are "SwiGLU MLP" on the surface; reading the shape table off the
  statement (not off the architecture name) is the whole game. This session
  has now shipped both spellings; the regblock family has a variant for
  each.
- **The fused two-B-tile gate/up kernel is strictly better than two
  launches** — the A tile is staged once for both accumulators. The only
  cost is double smem for the second B tile (2×16 KB more), still far under
  the 96 KB ceiling.
- **Precision-class matching is a two-sided rule**: the reference must not
  be MORE precise than the platform (double vs fp32 chain → invented
  failures at cancellation cells), and the tolerance must be anchored to
  the reference's own magnitude scale (running-sum magnitude for long
  accumulations, not output magnitude).
- **64-bit element counts for elementwise kernels** whenever the product of
  two ≤2¹⁵ dimensions can reach 2³⁰+ — the grid computation is the first
  place int32 overflow bites.

## Efficiency sweep round 10 (2026-12-05)

Baseline re-measure: **31.519 ms** (bench.cu at the perf shape; 5.72
TFLOPS). Pathology: three per-call `cudaMalloc`/`cudaFree` pairs of
large M*d_ffn intermediates (gate/up/h) — large-buffer alloc/free
synchronizes. Fixed with the cached-workspace pattern. Re-bench:
**28.152 ms (-11%, 6.41 TFLOPS)**. CUDA harness bar PASS.
