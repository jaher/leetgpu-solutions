# multi-head-latent-attention — transcript

## Goal

LeetGPU #114 (hard). One decode step of DeepSeek-style MLA with weight
absorption: `q̃_h = q_nope_h·W_UK_h`; scores
`(q̃_h·c_t + q_pe_h·k_pe_t)/√(d+rope)`; softmax over the cache;
`latent_h = Σ a·c`; `o_h = latent_h·W_UV_h`. The latent cache
(S × (rank+rope)) is never materialized into per-head keys — folding
W_UK into the query is the point. Perf shape H=128, S=4096, rank=512,
d=128, rope=64 (DeepSeek-V3: 9.4 MB cache, 1.16 GFLOP).

## Design

Six streaming kernels, no score matrix in HBM:

1. **`ml_qtilde2`** — q̃ per head (H×rank from H×d × per-head (d,rank)
   W_UK), grid-strided over rank (up to 512).
2. **`ml_maxL`** — one warp per cache row: score dot (latent part +
   decoupled rotary part, shared k_pe across heads), scale; per-row
   partial (m = s, L = 1) to global.
3. **`ml_reduce2`** — per-head serial online merge of the S partials
   into global (m, L): scalar work, one thread per head.
4. **`ml_weights`** — w_{h,t} = e^{s−m}/L recomputed and stored
   (H×S floats, 2 MB at perf shape — cheaper than recomputing the
   score inside the latent kernel per rank element).
5. **`ml_latent`** — thread per (head, rank element): latent[r] =
   Σ_t w_t·c_t[r], kv reads coalesced across the rank threads.
6. **`ml_proj`** — o = latent·W_UV per head (thread per output feature,
   rank-serial dot — the per-head (rank, d) projection).

## Development with failures

1. **Two kernels in the first draft were left as broken placeholders**
   (ml_qtilde with a nonsense gridDim.y probe, ml_reduce with a
   half-written merge) — caught by reading the file before the first
   compile, deleted, and replaced with the working versions.
2. **ml_maxL's partials were per-CHUNK but written by all 8 warps** —
   one warp per cache row within a block, each writing the same
   (h, chunk) slot: last-writer-wins destroyed 7 of every 8 positions'
   partials. Signature: the S=2 example got latent = [1,1] instead of
   [0.5,0.5] — weights unnormalized (L = 1 instead of 2). Fix: per-ROW
   partials indexed (h, t).
   **When a block covers N rows with one warp each, any per-block
   output slot must be per-ROW (or written by a single designated
   warp) — "chunk" slots and "warp-parallel rows" don't compose.**
3. **ml_qtilde2 used one thread per rank element with 256 threads** —
   rank = 512 left q̃[256..512) never written (stale cudaMalloc memory).
   Signature: all small cases (rank ≤ 128) pass, the 1k case (rank 512)
   fails with ~2x-off outputs — the uninitialized half of q̃ contributes
   garbage scores. Fix: grid-strided loop over rank.
   **The third launch-geometry-derives-from-parameter failure this
   session (RoPE grid, f32 downcast, warp-per-b, now this): thread-per-
   element kernels must cover the parameter's full range.**

## Verification

- `harness/specs/multi-head-latent-attention.cu`: statement example
  (hand-checked [2.0, 3.0; 0.6405, 0.3595]), single position (softmax
  degenerates), zero-query (uniform attention), zero-cache (zero
  output), pow2 shapes, non-pow2 (S=30/255, rank=48/96), realistic 1K
  decode at rank 512, perf shape H=128/S=4096/rank=512 — sampled heads
  (0, mid, last) against a CPU double reference computing the full
  absorption path per head. Tolerance 1e-3 + 1e-3 rel. All 10 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at H=128, S=4096, rank=512, d=128, rope=64, best of 5:

| variant | time | throughput |
|---|---|---|
| six-kernel absorption pipeline | **4.86 ms** | 0.24 TFLOPS, 16 GB/s |

The latent accumulation (Σ_t w·c, 537 MFLOP with one thread per rank
element looping S=4096) and the weight pass dominate; ml_proj's 16K
threads underfill the GPU. Known headroom: split the latent S-loop
across more threads with a second-stage reduce, and turn ml_proj into
a regblock — deferred; correctness and the absorption structure are
the deliverable here.

## Teaching pass

- **Weight absorption is an algebraic rewrite, not a kernel trick**: the
  per-head keys never exist; q̃ (one small GEMM), a shared-latence
  softmax, and one up-projection replace per-head K/V materialization.
  The cache traffic drops from H·S·2d to S·(rank+rope) — 8× at this
  shape.
- **The shared-k_pe subtlety**: the rotary term adds q_pe·k_pe with the
  SAME k_pe for every head — one extra rope-fold dot per row, not per
  (head, row) K material.
- **Two partials-layout bugs in one problem** (chunk-slot write race,
  thread-range underlaunch) — both are the same meta-lesson: the
  output-slot geometry and the thread geometry must be derived from the
  same parameter as the work decomposition, and every kernel needs a
  test case at the parameter's maximum (rank=512 caught the second bug;
  only S=2 caught the first).
- **Small-case-passing + big-case-failing = a range bug somewhere** —
  here rank > 256. The generator's shape ladder (small → realistic →
  perf) is designed to catch exactly this; never skip the realistic
  case because "the small ones passed".
