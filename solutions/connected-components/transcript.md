# Connected Components — transcript

## Goal
Label every vertex of an undirected graph (N ≤ 1M, M ≤ 5M, self-loops/duplicates
allowed) with the minimum vertex ID in its component. Perf shape N=1M, M=5M.

## Design (shipped)
Shiloach-Vishkin style hooking + pointer jumping as flat kernels, iterating until a full
round changes nothing:

1. **hook** — one thread per edge: `pu = parent[u]`, `pv = parent[v]`; the smaller root
   `atomicMin`s itself into `parent[larger_root]`. Every root adopts its minimum
   neighboring root each round. Self-loops/duplicates are naturally harmless (`pu == pv`
   writes nothing).
2. **compress** — one thread per vertex: `parent[v] = parent[parent[v]]` (one level per
   call), keeping chains short so the hook pass sees roots quickly.
3. A device flag (`*changed = 1` on any write) is read back per round; loop ends when
   neither pass changed anything. At fixpoint `parent[v]` is a root and adjacent roots
   are merged — `parent[v]` IS the component's minimum ID, and the compression ran in
   place on `labels`, so no final copy.

## Development (failures and fixes)
- No correctness failures this time — the spec suite (including a 1000-vertex path
  graph, the deep-chain worst case for convergence, and a min-centered star) passed on
  the first run, as did the 5M-edge perf shape.
- Design note: pure min-label propagation (atomicMin on labels of both endpoints, no
  pointer jumping) was rejected up front — it converges in O(diameter), which is O(N)
  on the path graph the spec includes. Hooking-on-roots + one-level jumping per round
  bounds the round count at O(log N).

## Verification
- `./harness/test.sh connected-components` → **PASS**: statement example, single-vertex
  self-loop, duplicate+self-loop mix, path-1000 (deep chain), star (min-centered hub),
  100-components, random 50k/200k, perf shape 1M/5M — exact int equality against a CPU
  union-find reference.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral: atomics + pointer chasing).

## Benchmarks (GB10, 2026-11-29, N=1M M=5M, best of 5)
- **1.96 ms** end-to-end (hook reads the 40 MB edge array per round; random-graph
  components converge in a handful of rounds).
- **Checklist**: coalescing ✓ (one edge/thread, strided grid); atomics ✓
  (`atomicMin` root hooking); warp shuffles/smem/tensor cores — NA (irregular access,
  no reuse window, integer graph traversal); vectorized I/O — evaluated: edge pairs
  could take int4 (2 edges/thread) but hook passes are a small fraction of runtime at
  this convergence depth; not worth the tail handling.

## Teaching pass
- Connected components on a GPU = hook smaller roots onto larger neighbors +
  compress parent chains, repeated. The pair bounds work per round (M + N) and rounds
  (O(log N)); skipping the compress half turns the path graph into an O(N)-round
  serial chain.
- The termination flag (`*changed = 1` from any thread, read back after the round) is
  the cheapest convergence probe — a single 4-byte D2H per round.
- Self-loops and duplicate edges need no special handling when the hook rule is
  guarded by strict inequality: equal roots write nothing.

## Efficiency sweep round 6 (2026-12-05)

Baseline re-measure: **1.935 ms** (bench.cu at N=1M, M=5M). Pathology:
per-call `cudaMalloc`/`cudaFree` of the 4-byte convergence flag. Fixed
with the cached-workspace pattern; the per-iteration D2H flag read stays
(it IS the loop condition — a required sync). Re-bench: **1.721 ms
(-11%)**. CUDA harness bar PASS.
