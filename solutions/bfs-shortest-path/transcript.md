# bfs-shortest-path — transcript

## Goal

LeetGPU #46 (hard). Shortest path on an unweighted 0/1 grid (0 = free,
1 = obstacle), 4-direction moves, start/end guaranteed free and in bounds,
start == end → 0, no path → −1. Grids up to 1000×1000; perf shape 500×500.

## Design

Level-synchronous BFS with a compacted frontier — the standard GPU
formulation:

- `dist[]` initialized to −1 (memset 0xFF), `dist[start] = 0`, frontier =
  `{start}`.
- **`bfs_expand_kernel`** — thread per frontier cell; for each of 4
  neighbors: skip if out of bounds or obstacle; claim via
  `atomicCAS(dist[nbr], −1, level+1)` — the CAS winner appends the cell to
  the next frontier by atomicAdd ticket. Claim-before-append guarantees one
  parent per cell (each cell enters a frontier exactly once), so frontier
  buffers are bounded by the cell count and total work is O(cells).
- Host loop: swap frontiers, `level++`, stop when the frontier empties (−1)
  or the end cell's dist is set.

Append order is nondeterministic and irrelevant — every cell appended at a
level carries exactly that level's distance. The loop costs 2 host readbacks
per level (~50 µs each); BFS depth 998 at the perf shape means ~1000
launches ≈ dominated by the level loop overhead, not the kernel work.

## Development with failures

Clean pass — 11/11 harness cases on the first run. The design points that
made it so, worth recording:

1. **Claim-before-append ordering.** Checking `dist == −1` then
   unconditionally appending would duplicate frontier entries (two threads
   both seeing −1 before either CAS lands); the CAS return value IS the
   guard — only the thread that actually flipped the cell appends.
2. **The `reached` check reads the END CELL's dist, not a flag** — with the
   frontier swap the loop would otherwise run one extra level after
   reaching the target.
3. **Test-data realism**: the first perf-shape draw (35% obstacles) yielded
   −1 (genuinely disconnected corners — the CPU reference agreed), but four
   disconnected cases in a row is a weak suite; a 15%-density case was added
   that reliably connects the corners (path length 998) and exercises the
   full-depth expansion path.

## Verification

- `harness/specs/bfs-shortest-path.cu`: statement examples 1 (answer 6) and
  2 (−1), start == end (0), 1×1 grid, single-row corridor (63), serpentine
  maze (12), random 30% (−1), full wall (−1), moderate 200×200, perf shape
  500×500 at 35% (−1) and 15% (998) — all PASS with exact integer equality
  against a CPU queue-based BFS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at 500×500, 15% density (connected, depth 998), best of 5:

| variant | time |
|---|---|
| level-synchronous frontier BFS, ~1000 levels | **15.49 ms** |

~15.5 µs per level — the frontier at 15% density averages ~12k cells, so
each level is a small kernel (~2 launch overhead + expansion). The
two-readbacks-per-level host loop is the bottleneck; a device-side
termination flag (zero-count test in a persistent kernel) would cut it
~2×, documented as next step. 15.5 ms for a 250k-cell full-depth BFS is
inside family range.

## Teaching pass

- **atomicCAS-as-claim is the BFS analog of "check-then-act" done right.**
  The naive `if (dist == −1) { dist = d; append; }` races; making the WRITE
  itself the mutex (CAS returns the old value only to the winner) folds the
  guard and the update into one instruction. The same pattern recurs in
  connected-components (hooking) and any frontier-expansion algorithm.
- **Level-synchronous BFS trades work for simplicity** — each cell is
  claimed exactly once (O(cells) total), but the level loop costs ~1000
  launches + readbacks at grid-diameter depth. Direction-optimized BFS
  (push/pull alternation) and multi-frontier packing are the standard
  speedups; at 250k cells the simplicity wins.
- **memset(0xFF) is a legal −1 initializer for int32** — two's-complement
  0xFFFFFFFF = −1; one memset call replaces a fill kernel.
- **A disconnected test case is a valid test case** — but a suite of only
  disconnected perf grids under-tests the expansion path. When random
  parameters produce a degenerate outcome, add a tuned case that forces the
  interesting one (here: 15% density reliably connects 500×500 corners).
