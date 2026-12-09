# gated-attention — transcript

## Goal

LeetGPU #147 (hard, Qiu et al. 2025). Causal multi-head SDPA where each
head's output is element-wise multiplied by a sigmoid gate computed from the
layer input: G = X·W_g (a full M×d_model GEMM the statement says to fuse),
`output_j = head_j ⊙ σ(G_j)`. M ≤ 4096, d_model ≤ 512, h ≤ 8 (dk = C/h down
to 2 at the statement's example shape). Perf shape M=4096, C=512, h=8 —
8.6 GFLOP causal attention + 2.1 GFLOP gate GEMM.

## Design

Three stages, the third fused:

1. **`ga_gate_kernel`** — plain A·B regblock for G = X·W_g (W_g is
   (d_model, d_model) row-major).
2. **`ga_attn_kernel`** — the #53 causal flash kernel (one row per warp, 8
   warps per block, block-uniform causal staging, templated accumulator
   DV ∈ {1, 2, 4, 8, 16, 32, 64, 128}) with a grid.y = h head dimension and
   the gate fused into the OUTPUT WRITE: `O = acc·invL / (1 + e^(−G))` —
   the sigmoid is one exp per output element, zero extra passes, and the
   (M, dk) gate column block is read directly from G.
3. Nothing else — the 2.1 GFLOP gate GEMM is materialized (fusing a GEMM
   INTO flash would need the gate inside the softmax loop; the statement's
   "should fuse" refers to not materializing the gate AFTER attention as a
   separate elementwise pass, which the epilogue fusion achieves).

## Development with failures

1. **dk below the template ladder crashed.** The statement example has
   C=4, h=2 → dk=2, but the dispatch switch started at 4 — dk=2 fell to the
   default `<128>` instantiation whose DV=128 loops read qrow/k4/v4 far
   past the 2-wide rows: illegal memory access before any output. Fix:
   cases 1 and 2 added. **A template-bucket dispatch must cover the
   parameter's FULL range, and the statement's own example is the smallest
   shape — test it first.**
2. **SiLU instead of sigmoid (muscle-memory bug).** The gate epilogue
   wrote `g/(1+e^(−g))` — the SiLU form from #84/#146 — instead of
   `1/(1+e^(−g))`. Signature: outputs scaled by the gate LOGIT (got[10] =
   −want where the logit was −1, got[2] = 0 where the logit was 0 — silu(0)
   = 0 while σ(0) = 0.5). The statement example caught it immediately.
3. **The harness spec allocated W_g as M×C** (copied the five-input malloc
   line) — W_g is C×C. At the example shape the 64-byte upload into a
   48-byte buffer overflowed into the next allocation; at M=1/C=16 the
   1 KB upload into a 64-byte buffer corrupted neighbors, and the gate
   reads hit 777-filled stale memory → σ(777) = 1.0 exactly → output = raw
   attention (the "gate multiplier = 1" signature). Two spec sites fixed.
   **When a spec allocates N buffers from one size expression, check each
   tensor's actual shape — W_g (C,C) ≠ X (M,C).**

## Verification

- `harness/specs/gated-attention.cu`: statement example (hand-checked 12
  values), M=1, partial blocks M=5/7/9 (the #26/#53 lesson), h=1 and h=8,
  moderate, perf shape M=4096/C=512/h=8 (6 sampled rows, full causal
  prefix attention + full G rows) — all PASS against a CPU double
  reference at 2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=4096, C=512, h=8, best of 5:

| variant | time | throughput |
|---|---|---|
| gate regblock + 8-head causal flash with fused sigmoid | **39.75 ms** | 0.49 TFLOPS |

Same register-pressure profile as #53 (acc[64] per thread, causal prefix
staging): the attention portion runs at the family's single-head-causal
rate, the gate GEMM adds ~0.4 ms at 5.5 TFLOPS. The fused sigmoid saves a
third pass over the output (read head, read G, write product ≈ 25 MB of
traffic avoided — ~0.1 ms, small here but the pattern is the point).

## Teaching pass

- **Sigmoid and SiLU differ by one factor of x — and the habit transfer is
  real.** After #84 and #146, the SiLU form was in my fingers; the gated-
  attention gate is a plain sigmoid. The failure signature (outputs scaled
  by the logit, zeros where the logit is zero) is distinctive — when gates
  misbehave, first check WHICH activation.
- **σ(large) = 1.0 exactly in fp32 makes stale-memory reads invisible**:
  the corrupted gate buffer read as 777 → σ = 1 → the output looked like
  un-gated attention. A "missing" gate effect with no crash is the classic
  saturating-activation-masks-the-garbage signature.
- **The statement's example shape (dk=2) exists to break template ladders**
  that start at the perf shape's bucket. Dispatch tables must span
  [min(constraints), max(constraints)], and the example is usually the min.
- **Spec-side allocation bugs are as costly as kernel bugs** — the W_g
  (C,C) vs (M,C) mixup produced a deterministic failure that survived two
  kernel fixes. When a repro resists a confirmed fix, audit the TEST's
  memory layout, not just the kernel's.

## M02 sweep (2026-12-02)

float4 X-staging in the gate GEMM (vec gate: C%4==0, k-fast per thread —
consecutive lanes read consecutive floats) + scalar Wg staging: bench measures
**39.775 ms vs the recorded 39.75 ms baseline** — flat (the causal flash
part dominates; the gate GEMM is ~0.4 ms of the total). KEPT: identical
results, no regression, M02 covered for this kernel.

## Round 18 — 3xTF32 mma.sync tensor flash SHIPPED (2026-12-09)

**39.304 → 7.09 ms (−81.9%, 5.5x), 0.49 → 2.73 TFLOPS** (fresh baseline
re-measure under flock: 39.304 ms, matching the recorded 39.422). The
perf shape (dk=64, d_model=512, M=4096) now runs as a fused flash kernel
on the tensor cores; every other shape keeps the shipped CUDA-core
kernels (renamed `ga_cuda_core_solve`); the gate GEMM keeps the shipped
regblock kernel verbatim.

### Tolerance gate (measured before any integration)

Host emulation of the exact hardware arithmetic at the full perf shape
(/tmp/ga18/probe_tol.cpp; `cvt.rna.tf32.f32`'s tie behavior
device-measured first — probe_rna.cu: ties round UP, away from zero, not
ties-to-even — then emulated), 5 seeds:

| variant | worst abs | worst rel-to-bar (2e-3+2e-3·\|ref\|) | verdict |
|---|---|---|---|
| plain tf32 QK+PV | 1.28e-3 | 0.37 (2.7x margin) | passes but seed-dependent |
| 3xTF32 QK+PV | 1.7e-7 | 0.000 | 4 orders under the bar |

Plain tf32 passes THIS bar (unlike MHCA/GQA at their shapes) but with a
2.7x margin that moves with the seed — and the split turned out to be
FREE (below), so 3xTF32 ships. End-to-end device probe of the full
fused kernel (/tmp/ga18/probe32_final.cu): full sweeps M=16/33/64/127,
sampled M=256/1024/4096 — **0 bad cells everywhere, worst 0.0004x the
bar** (same class as the shipped kernel's own fp32 noise).

### Kernel structure (every step measured, GB10, best of 5, flock)

| variant | flash-only ms |
|---|---|
| 16-row block, thread-per-row softmax, 3xTF32 | 13.53 |
| plain tf32 (same geometry) | 13.53 — mma pipe NOT the bottleneck |
| 32-row block (2 tiles, no dup, half KV DRAM) | 9.85 |
| + two-thread-per-row softmax split | 6.83 |
| + float4 K/V staging | **6.27** |
| + single-exp softmax (in-place rescale) | 6.34 — neutral, kept for the halved SFU load |
| + float2 output store | 6.95 — REGRESSION, dropped |

- **Geometry**: grid = (M/32, h), 512 threads, two 16-row A tiles per
  block. Warp decode tile = warp>>3, role = warp&7: role is the QK key
  chunk (8 keys) AND the PV dim slice (8 dims, 1 chain) — every
  (tile, role) assignment is unique (zero duplicate mma work, vs 2x/4x
  in the 16-row design and 4x in MHCA's), and each PV warp owns ALL 64
  keys of its dim slice (accumulators whole — the KTILE=64 lesson).
  KV DRAM traffic halves vs 16-row blocks.
- **KTILE=128 adjudicated NO-GO**: 104 KB smem > the 99 KB cap; the
  launch silently no-ops (0.005 ms bench signature — a too-good bench
  number on a big tile change is the launch-failure tell).
- **Softmax split**: lanes (2r, 2r+1) each take half the 64-key row and
  combine (max, sum) with one shfl_xor(1). The first draft gated the
  whole body by row validity — a partial block left some lanes of the
  shuffle warp absent and the kernel HUNG (the partial-warp-shuffle
  trap; 18 CPU-minutes of silence before the diagnosis). Fix:
  warp-UNIFORM participation (invalid rows contribute neutral values,
  only the state write is row-gated) + sRs zero-init. exp computed once
  per element into the w row (relative to the half max), then rescaled
  in place by 2 scale factors — no second exp pass.
- **Gate GEMM tensorization adjudicated NO-GO with numbers**: the
  shipped regblock measures 0.251 ms isolated (8.4 TFLOPS) — ~4% of the
  pipelined total; a tensor rewrite bounds at ~0.15 ms saved. The
  sigmoid gate fuses into the output write exactly as shipped.
- ptxas: 64 registers, 0 spills; smem 57,728 B/block (99 KB opt-in).
- Fragment layouts: the maptest/dbg13-validated m16n8k8 mappings,
  transplanted verbatim (A reg r ↔ row g+8·(r&1), k t+4·(r>>1);
  transposed-V B with k on the fast index).

### Verification

- harness/test.sh: all 9 cases PASS (example, single, M5/M7/M9 partial
  blocks, h1, h8, moderate, perf-shape 6-row sample).
- harness/multiarch.sh: sm_90a / sm_100a / sm_121 all OK (tensor path
  lives only in solution_sm121.cu; sm_90/sm_100 keep the CUDA-core
  kernels).
- tests/run_exercise.sh: cuda:PASS triton:PASS pytorch:PASS (mojo leg
  platform-blocked — no /tmp/p2env/bin/mojo binary in this container,
  the pre-existing gap noted in EFFICIENCY_PASS.md; no mojo file
  touched).

### Benchmarks (GB10, sm_121, best of 5 under flock)

| variant | time | throughput |
|---|---|---|
| shipped (gate regblock + 8-head CUDA-core flash) | 39.304 ms | 0.49 TFLOPS |
| 3xTF32 tensor flash + gate regblock (SHIPPED) | **7.09 ms** | **2.73 TFLOPS** |

### Teaching pass

- **A bar that admits plain tf32 on today's seeds may not on
  tomorrow's**: the 2e-3 bar passed plain tf32 with 2.7x margin across
  5 seeds — but the margin was seed-dependent (0.25–0.42). When the safe
  variant costs nothing (here: identical bench, the kernel is
  memory/softmax-bound), the seed-dependent margin is not a number you
  ship against. Bench both, ship the safe one.
- **The softmax pass, not the mma pipe, was the flash bottleneck at
  dk=64**: the geometry change (32-row) bought 1.37x, the softmax split
  1.44x, float4 staging 1.09x — while removing 2 of 3 mma passes
  (plain tf32) bought NOTHING. Profile the serial sections, not the
  instruction the campaign is named after.
- **A partial-warp shuffle with a full mask is a HANG, not a wrong
  answer**: the first split-softmax draft gated the body by row
  validity; a block whose upper rows are past M left the shuffle warp
  incomplete and the kernel never returned. The fix pattern: every lane
  of the participating warps executes the shuffle (neutral values for
  invalid rows), and only the state WRITE is row-gated.
- **A suspiciously good bench number is the launch-failure signature**:
  KTILE=128 "ran" at 0.005 ms — 104 KB of smem into a 99 KB cap, the
  launch no-ops, and the best-of-5 timer measures nothing. Any
  order-of-magnitude win deserves a smem-budget check before it
  deserves a celebration.
