# Transcript — bfs-shortest-path (PyTorch, GB10)

**Problem (#46, hard):** 4-direction BFS, same contract.

## Design

The frontier-free min-relax as pure tensor ops: shift the (rows,
cols) dist plane in the 4 directions (`shifted[1:,:] =
min(shifted[1:,:], dist[:-1,:])` etc.), then
`where(free & (shifted < dist), shifted + 1, dist)`. Each iteration
is one full-grid relax; loop until dist[end] is finite (answer) or
the plane stops changing (-1).

- Boundary handling comes free from the shifted-tensor construction
  (a shift off the edge reads the old INF fill).
- The result is written into the spec's 1-element out tensor
  (standard phase-2 convention for scalar results).

First try — no bugs (the -1-sentinel trap was caught in the Mojo
variant, see that transcript; this version used INF from the start).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh bfs-shortest-path --skip-cuda
PASS bfs-shortest-path (triton:PASS pytorch:PASS mojo:PASS )
```
