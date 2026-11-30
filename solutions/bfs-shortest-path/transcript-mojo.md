# Transcript — bfs-shortest-path (Mojo 1.2.0, max.gpu, GB10)

**Problem (#46, hard):** 4-direction BFS, same contract.
`relax_kernel` = thread per cell, 4 neighbor mins (explicit bounds
branches), min-relax with per-cell changed flags (benign duplicate
stores). Host loop copies the dist plane back each stage and breaks
on dist[end] set or no-change. Host reference: plain ring-buffer
BFS.

## Bugs hit

1. **The −1 sentinel inverts min-relax** (the conceptual one): the
   device dist plane was initialized to −1 ("unvisited", the host
   BFS convention) — but the relax test `best + 1 < d` is FALSE for
   d = −1 (visited cells look smaller than everything, unvisited
   cells never relax), so the wave never leaves the start and every
   case returned −1. Min-relax semantics need a LARGE unvisited
   sentinel (2^30): `best + 1 < d` fires for unvisited cells and
   the reached test is `dist[end] != SENT`. The Triton/PyTorch
   versions used INF from the start and never hit this.
2. **Int32/Int casts** at the usual boundaries (queue writes,
   `result = Int(dist[ncell])`, the rng comparison
   `(rng_state >> 33) % 100 < dens` needs an Int lhs).

## Verification

```
$ /tmp/p2env/bin/mojo solutions/bfs-shortest-path/bfs_shortest_path.mojo
case  4 x 4  kind= 0  ok (bad  0 )
case  1 x 64  kind= 1  ok (bad  0 )
case  7 x 7  kind= 2  ok (bad  0 )
case  100 x 100  kind= 3  ok (bad  0 )
case  50 x 50  kind= 4  ok (bad  0 )
bfs-shortest-path mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh bfs-shortest-path --skip-cuda
PASS bfs-shortest-path (triton:PASS pytorch:PASS mojo:PASS )
```
