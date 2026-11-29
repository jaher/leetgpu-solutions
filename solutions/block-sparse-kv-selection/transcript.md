# block-sparse-kv-selection — transcript

## Goal

LeetGPU #119 (hard). One decode step of query-aware block-sparse
attention (NSA/Quest style): mean-pool K into `block_size`-position
block summaries, score each block with the UNSCALED dot Q·mean(K),
keep the top min(num_selected, num_blocks) blocks (ties → smaller
index, deterministic), then one softmax attention (scale 1/√d) over
the selected positions only. Tail blocks average only existing
positions. Perf shape H=32, S=8192, d=128, bs=64, sel=32 — 128
blocks, 32 kept, 2048 of 8192 positions read at full resolution.

## Design

Three kernels:

1. **`bk_pool`** — block per (summary block, head), 256 threads: one
   thread per feature averages the block's rows into smem, then writes
   the mean vector. Reads all of K once (0.13 GB at the perf shape —
   the unavoidable summarization pass).
2. **`bk_select`** — block per head: cooperative scoring of all nb
   summaries (unscaled dots), then kmax rounds of block-argmax-with-
   masking (winner set to −inf each round). The leftmost-wins argmax
   reduction gives the statement's ties-toward-smaller-index rule for
   free — no sort needed.
3. **`bk_attn`** — block per head, two-pass softmax over the packed
   selected positions: pass 1 scores (each thread dots its positions,
   scale folded in), block max; pass 2 exp weights + block sum, then
   per-feature weighted V accumulate (thread per feature, serial over
   positions — V rows are read once per feature group).

Workspace (means + selected indices) cached across calls with
geometric growth.

## Development with failures

1. **The first cut spent 1.6 ms in cudaMalloc/cudaFree** — two
   allocations per call at the perf shape, more than both real kernels
   combined (pool 0.586 + attn 0.390 ms). Caching the workspace
   (grow-on-demand) removed it.
2. **The thread-per-head selection kernel with register arrays
   `best[256]`/`bidx[256]` spilled to local memory and ran on 32
   threads total: 0.826 ms** — the single biggest kernel. Replaced with
   block-per-head cooperative scoring + argmax rounds: the whole
   selection dropped below measurement noise. **A "simple O(n·k)
   insertion sort on one thread" is the wrong shape on a GPU even when
   the algorithm is trivially correct — register arrays indexed by
   runtime values spill, and one-thread-per-head leaves the machine
   idle.**
3. The kernels themselves passed the spec on the first run — the
   block-uniform staging discipline, the deterministic-tie rule (leftmost
   argmax), and the partial-tail mean (cnt divides only existing rows)
   were all pre-loaded from earlier problems.

## Verification

- `harness/specs/block-sparse-kv-selection.cu`: statement example
  (hand-checked [2,3; 6,7]), single-position single-block, partial
  tail, dense (sel > nb), zero-Q (all scores tie → smallest indices —
  exercises the tie rule), zero-K (uniform over first sel blocks),
  pow2 shapes, non-pow2 with tails (S=30/bs=8, S=255/bs=25), realistic
  1K decode, perf shape — sampled heads (0, mid, last) for the big
  cases against a CPU double reference with a stable_sort on (score
  desc, index asc). Tolerance 1e-4 + 1e-4 rel (platform atol/rtol).
  All 12 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at H=32, S=8192, d=128, bs=64, sel=32, best of 5:

| variant | time | effective bandwidth |
|---|---|---|
| first cut (malloc per call, thread-per-head select) | 2.57 ms | 78 GB/s |
| + cached workspace | 2.34 ms | 86 GB/s |
| + block-per-head select (shipped) | **1.00 ms** | **201 GB/s** |

2.5× cumulative, all of it overhead removal — the pool kernel was
already at 222 GB/s (near the 232 peak) and attention at 180 GB/s.
The remaining split: pool 0.59 ms (reads all of K — the
summarization cost the whole technique exists to amortize), attention
0.39 ms (reads only the selected 2/32 of K+V). The selection step is
now effectively free.

## Teaching pass

- **Profile the gaps, not just the kernels.** Kernels summing to 0.98 ms
  in a 2.57 ms wall time means 1.6 ms is launch/alloc overhead — and
  cudaMalloc in a solve() called per decode step is exactly the kind of
  hidden cost that never shows in a kernel-level profile. Cache the
  workspace.
- **Deterministic top-k wants argmax rounds, not sorts.** k rounds of
  "find max, mask it" with a leftmost-wins reduction is naturally
  tie-correct, needs no sort network, and parallelizes across a block.
  The insertion-sort-on-a-thread version was correct and 0.83 ms.
- **The summarization pass is bandwidth but the selection is free** —
  the whole point of block-sparse attention: read 100% of K at d=128
  for the means (unavoidable), then 2/32 of K+V for the actual
  attention. Compare dense decode: this shape reads ~0.20 GB vs 1.07 GB.
- **Tie rules are test surface**: the zero-Q case (all block scores
  exactly 0) makes the ties-toward-smaller-index rule the ONLY thing
  distinguishing outputs; a sort-based selection with unstable ordering
  fails it. The argmax-rounds design passes it by construction.
