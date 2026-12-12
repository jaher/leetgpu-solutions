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

## Round-23 p03 — 128x128 regblock tile (2026-12-12, WIN -11.3%)

Round 23 p03 called this "the lowest roof% of the cluster" (20.7%) and asked
to "find the real limiter (likely staging or the SwiGLU elementwise between
GEMMs)". The second half of that guess is wrong, and finding out what is right
is the whole win.

### Phase attribution (the measurement that redirected the round)

Timed each of the three kernels separately at the perf shape
(M=512, d_model=4096, d_ffn=14336):

| phase | ms | share | TFLOPS |
|---|---|---|---|
| 1. fused gate+up GEMM | 17.370 | 63.4% | 6.92 |
| 2. swiglu elementwise | 0.363 | **1.3%** | — |
| 3. down GEMM | 9.662 | 35.3% | 6.22 |
| whole solve() | 27.373 | | |

**The elementwise is 1.3% of the runtime** — round 18's hypothesis is refuted
outright. And both GEMMs run at the *same* ~6.5 TF, which says the limiter is
the regblock kernel itself, not the fusion and not the glue between them.

### Why the regblock was slow here

The comparison that identified it: matrix-multiplication (round-23 p02) reaches
14.04 TF with the same regblock family, while this kernel manages 6.5 TF. The
difference is the shape. At M=512 there are only **8 row-tiles** (512/64), so
each 64x64 tile gives a thread too little output work per staged A/B byte —
the load:FMA ratio is poor exactly where the tile is small relative to the
reduction. Widening the tile doubles the outputs per staged byte.

### The change

`WB/WN 64 -> 128`, `WR 4 -> 8` (8x8 = 64 outputs per thread). The thread count
is unchanged: 128*128/(8*8) = 256, matching the existing `dim3(16,16)` launch.

| phase | before | after | delta |
|---|---|---|---|
| gateup GEMM | 17.356 | 15.550 | **-10.4%** |
| down GEMM | 9.627 | 8.047 | **-16.4%** |
| **whole solve()** | **27.14** | **24.08** | **-11.3%** |

6.65 -> 7.49 TFLOPS. Registers 80 -> 127 (gateup), 40 -> 127 (down); no spills.

### Verification

```
$ bash harness/test.sh swiglu-mlp-block
example      ok
1x1x1        M=1 D=1 F=1: ok
odd          M=5 D=7 F=13: ok
neg-gate     M=8 D=16 F=24: ok
moderate     M=64 D=256 F=512: ok
perf-shape   M=512 D=4096 F=14336 (16 rows): ok
swiglu-mlp-block: all ok
PASS
$ bash harness/multiarch.sh swiglu-mlp-block
== swiglu-mlp-block: solution_sm90.cu (sm_90a) OK
== swiglu-mlp-block: solution_sm100.cu (sm_100a) OK
== swiglu-mlp-block: solution_sm121.cu (sm_121) OK
```

- Standalone w8 pipeline vs an fp32 CPU reference: **6/6 shapes exact
  (worst = 0)**, including M=128/dm=256/dffn=512.
- The odd/tail shapes (M=5 D=7 F=13) pass through the 128x128 tile's tail
  guards unchanged.
- Phase-2 legs (triton/pytorch/mojo) fail on the **unmodified baseline too** —
  `/tmp/p2env` is absent after the Dec 10 outage, a platform gap not a code
  change.

### Teaching pass (addition)

- **Attribute phases before believing a hypothesis.** Round 18 guessed the
  SwiGLU elementwise was the limiter; timing the three kernels showed it is
  1.3% of runtime. One `cudaEvent` bracket per kernel cost minutes and
  redirected the entire round to the GEMM tile shape.
- **Compare against a sibling kernel at a known rate.** The regblock family
  hits 14.04 TF in matrix-multiplication and 6.5 TF here. That gap — not an
  absolute roofline number — is what pointed at the tile shape, because the
  only structural difference is the row-tile count (8 vs 64).
- **A small M is a tile-shape problem, not a bandwidth problem.** The naive
  read ("M=512 means little parallelism") suggests split-K; the actual issue
  was outputs-per-staged-byte within a tile.
