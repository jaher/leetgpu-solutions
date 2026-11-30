# Transcript — all-pairs-shortest-paths (Triton, GB10 / sm_121)

**Problem (#73, hard):** Floyd-Warshall on an N×N row-major fp32
matrix; +inf = no edge, diagonal 0, no negative cycles; k steps in
order. d[i][j] = min(d[i][j], d[i][k] + d[k][j]). Tolerance
1e-3 + 1e-4 rel; inf mismatch = hard fail. Perf N=2048.

## Design

One kernel launch per k (the k loop is inherently sequential — step
k+1 reads step k's output), each launch a 2D grid of 64×64 tiles,
thread per cell:

- `dik` (row column k) and `dkj` (row k) are broadcast loads —
  L2-hot across the grid.
- The classic intra-launch hazard (another block writing d[i][k]
  while this thread reads it) is SAFE by FW construction: d[k][k] =
  0 makes both row k and column k relax to themselves during step
  k, so no cell read this step is written this step.
- IEEE inf carries the no-edge algebra (inf + x = inf, min keeps
  inf; no NaN path since inf − inf never occurs).
- fp32 per-cell accumulation — the tolerance is an fp32-chain class
  (the fp64 reference adds along paths in double, but path sums of
  ≤ N terms at weights ≤ 8 stay far inside 1e-3 + 1e-4·|d|).

Triton detail: the (64, 64) tile loads with `other=inf` handle
ragged edges; the k-loop is on the host (Python), N launches of a
trivially parallel kernel.

## Spec harness (`harness/specs2/all-pairs-shortest-paths.py`)

fp64 vectorized reference (`ref = min(ref, ref[:, k:k+1] +
ref[k:k+1, :])` per k — exactly the CUDA harness's sequential
order), 777-prefilled outputs, 7 cases mirroring the CUDA spec:
the statement example (verified: 0→2 = 8, 0→3 = 9, 1→3 = 4), single
vertex, negative-weight DAG, dense non-negative, sparse chain with
back edges and skips, moderate 256, reduced perf 512. check() treats
inf/inf as equal and any one-sided inf as hard fail.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh all-pairs-shortest-paths --skip-cuda
PASS all-pairs-shortest-paths (triton:PASS pytorch:PASS mojo:PASS )
```
