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
| six-kernel absorption pipeline (round-5 ship) | 4.86 ms | 0.24 TFLOPS, 16 GB/s |
| round-21 tensor path (6-call 3xTF32 score + latent GEMMs, parallel reduce, elementwise weights, cached workspace) | **0.909 ms** | 1.27 TFLOPS |

## Round 21 — tensorization (2026-12-09)

**Stage timing first** (per-kernel events, flock bench): qtilde 0.138 /
maxL 0.629 / reduce 0.279 / weights 2.763 / latent 0.352 / proj 0.139 ms
(4.300 kernel time; the bench's 4.81-4.86 includes ~0.5 ms of per-call
mallocs). The "latency-bound phases" adjudication from round 8 was wrong at
this scale: the two dots over the 576-wide cache rows are 3.39 ms of the
4.30 — genuine GEMM work.

**Tolerance gate FIRST** (host probes, harness input distribution, bar
1e-3 + 1e-3·|ref| vs double): the standard 3xTF32 split (T52,
Ah·Bh+Ah·Bl+Al·Bh) is NOT sufficient here — the dropped Al·Bl term sums to
~1e-1 raw over K=576 (raw score err ~8e-2; end-to-end worst err/bar 13-20x,
456/512 cells bad; plain tf32 100% bad at 84-110x). The **6-call split**
adds Al·Bl via each low part's own tf32 sub-split (al = alh + all_,
bl = blh + bll; keep alh·blh + alh·bll + all·blh, drop only all_·bll at
~2^-33 relative): raw score err 5-7e-4, end-to-end worst err/bar
0.07-0.16 across 10 seeds — 6-14x under the bar with the softmax
sensitivity (uniform score noise ε moves the output bar ratio by ~355·ε,
measured) folded in. The fp32-control pipeline measures 4e-5: the 6-call
path is ~3 orders above the control but ~7-70x under the bar on the
shipped kernel (see below).

**Stage adjudication:**
- **scores → tensor**: q̃[H][rank]·c^T[rank][S] batched over heads is ONE
  GEMM (M=16 heads/block, N=256 positions, K=576). 6-call mma m16n8k8,
  grid (S/256, H/16), 512 threads; each warp owns 16 positions (2
  n-windows) with register accumulators across the whole k loop; A tile
  (16×576 q̃|q_pe) staged once, B in 32-wide k-chunks. **0.312 ms**
  (vs 3.392 for maxL+weights). The rope term is just k-columns
  [rank, rank+rope) of the same GEMM — no separate dot.
- **softmax state**: the score kernel's epilogue reduces each 256-position
  tile to (max, Σexp(s−tilemax)) — the exact decomposition a parallel
  two-stage reduce merges per head (L = Σ_tile l_tile·e^{m_tile−m}).
  **0.003 ms** (vs 0.279 serial one-thread-per-head).
- **weights → elementwise**: the scores are already computed and stored
  (H·S floats, 2 MB); w = exp(s−m)/L is one elementwise pass.
  **0.006 ms** (vs the 2.763 ms recomputed dot).
- **latent → tensor**: w[H][S]·c[S][rank], K=S=4096. Same 6-call split,
  grid (rank/128, H/16), warp owns 8 rank columns, register accumulators.
  **0.229 ms** (vs 0.352). Probe: per-element latent err ~5e-7; full
  chain (6-call scores + 6-call latent + f32 projection) worst err/bar
  0.07-0.16 across 10 seeds — 0 bad cells.
- **qtilde / proj → NO-GO (mma-inexpressible)**: both are batched GEMVs
  with a PER-HEAD B matrix (W_UK[h], W_UV[h]); the mma B operand is shared
  across the 16 A rows, so per-row B cannot be expressed. CUDA-core
  kernels stand (0.138 + 0.139 ms = 31% of the new wall).
- **workspace caching** (muon-optimizer pattern): 7 per-call
  cudaMalloc/Free pairs ~0.5 ms → static grown-on-demand buffers.

**Probe-caught crash class**: the first version set the
cudaFuncSetAttribute (max dynamic smem) ONCE with the first call's size —
later larger shapes silently failed to launch and produced garbage from
stale buffers. Only the multi-shape edge probe caught it (each shape alone
in a fresh process PASSED); the per-shape harness never hits it because
every process runs one shape. Fix: set the attribute every call and
delegate to the CUDA-core path if refused. **A once-only attribute is a
cross-call state bug — exactly the class single-shape test suites cannot
see.**

**Verification (round 21)**: harness 11/11 cuda PASS (the tensor path
covers pow2b, 1k, perf-shape; H<16/S<256/rank<32 shapes take the
CUDA-core fallback); full-head edge probe (all heads, not sampled) at
H=16/S=256/r=32, H=32/S=1024, H=16/S=512/r=64, H=128/S=4096 — 0 bad
cells, worst err/bar 0.0002-0.014; perf-shape seed sweep (4 seeds, all
128 heads) worst err/bar 0.0097-0.014. multiarch OK (sm_90a/sm_100a keep
the CUDA-core pipeline; sm_121 the tensor path). triton/pytorch PASS;
mojo: pre-existing platform gap (/tmp/p2env/bin/mojo missing, same as
every round-21 problem).

**Result: 4.807 → 0.909 ms (−81.1%, 5.3x), 1.27 TF.** Remaining floor:
qtilde+proj batched GEMVs 0.277 ms (mma-inexpressible), score GEMM
0.312 ms and latent 0.229 ms (staging-bound; cp.async pipelining is the
identified next lever, not taken).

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
- **Round 21**: a per-shape test suite cannot catch cross-call state bugs.
  The once-only cudaFuncSetAttribute passed every single-shape process and
  corrupted every multi-shape process; only a deliberately multi-shape
  probe exposed it. When a solution caches launch state, test the cache
  transitions, not just the steady state.
- **The 3xTF32 split is not a fixed accuracy floor** — its dropped Al·Bl
  term scales with K and with |a||b|; at K=576 with N(0,1) operands it is
  1e-1-class raw (20x over this bar) while at K≤128 in earlier problems it
  was under the bar. The 6-call variant (split the lows too) recovers
  ~2^-33-class residual for 2x the mma calls — cheaper than falling back
  to CUDA cores when the tensor speedup is 10x.

## Round-24 p04 launch-overhead adjudication (2026-12-12, VERIFIED — launch share 12.9%)

Round 24 family A rule 1: measure the launch-overhead share first, and only
pursue a technique if it exceeds 20% of wall.

| quantity | value |
|---|---|
| `solve()` wall (6 launches) | **0.1253 ms/call** |
| null kernel launch floor | **0.0027 ms/call** |
| 6 x floor / wall | **12.9%** |

12.9% is below the 20% gate, so **VERIFIED** — no graph/PDL technique pursued.
This is the closest of the round's family-A problems to the gate, and it is
still under it: the six-kernel pipeline (qtilde2, maxL, reduce2, weights,
latent, proj) spends ~16 us of its 125 us on launch overhead, leaving ~109 us of
real work. A graph capture could in principle recover part of that 16 us, but
the round's own threshold puts it out of scope, and the pointer-stability cost
of graph replay (the platform passes different buffers per call, so either
`cudaGraphExecKernelNodeSetParams` updates or a copy-in to fixed buffers) would
add traffic against a 16 us prize.

No solution change; harness still PASS.
