# Transcript — bfs-shortest-path (Triton, GB10 / sm_121)

**Problem (#46, hard):** 4-direction BFS on a 0/1 grid (0 = free, 1
= obstacle); return the shortest path length or -1 (exact int).
Start/end guaranteed free and in bounds; start == end → 0. Perf
shape 500×500.

## Design

Level-synchronous BFS with the FRONTIER-FREE formulation — no
atomics, no compaction, no ticket counters (impossible on the Mojo
path anyway, and simpler everywhere):

- `_relax_kernel` — thread per cell: min of the 4 neighbors' dists
  (INF past bounds via masked loads), +1, stored where smaller than
  the current value and the cell is free. A cell claimed at level L
  by ANY neighbor gets L+1 — the first claim is optimal by BFS
  (uniform-cost, unit edges), so there is no claim race to resolve.
- Changed flags per cell (benign duplicate store of 1 — no atomics)
  drive the host loop; dist[end] read each stage.
- O(diameter) stages × O(cells) work; ~600 stages at the perf
  shape, each a trivially parallel full-grid pass.

The CUDA version's compacted-frontier design (atomicCAS claim +
atomicAdd ticket) is the classical GPU BFS, but the frontier-free
min-relax has identical semantics for unit-edge grids and needs no
atomics at all.

## Spec harness (`harness/specs2/bfs-shortest-path.py`)

Scalar result conforms to the phase-2 out-buffer convention (a
1-element int32 tensor appended to the args; `check(args)` reads
it). Host deque-BFS reference; 11 cases mirroring the CUDA spec:
both statement examples (6 / -1 verified), start==end, 1×1,
corridor, serpentine ring, random 30%/40%/35%/15%, walled.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh bfs-shortest-path --skip-cuda
PASS bfs-shortest-path (triton:PASS pytorch:PASS mojo:PASS )
```
