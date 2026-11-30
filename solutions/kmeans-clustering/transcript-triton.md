# Transcript — kmeans-clustering (Triton, GB10 / sm_121)

**Problem (#20, hard):** Lloyd's algorithm on 2D points. Per
iteration: (1) assign each point to the nearest centroid (squared
Euclidean, ties to the LOWEST index via strict `<`), (2) recompute
each centroid as the mean of its assigned points; empty clusters
keep their previous centroid. The update runs even on the no-change
iteration (final centroids = means of the final labels), then early
stop. Labels must match EXACTLY; centroids 1e-2 + 1e-2 rel.

## Design

Per iteration, two kernels (the CUDA design, host-orchestrated):

- `_assign_kernel` — one program per point, scalar loop over all k
  centroids (2 loads each), fp32 squared distances, strict `<`
  argmin keeps the first minimum on ties. No `changed` counter —
  the host compares the label tensor to a clone (no atomics).
- `_update_kernel` — one program per centroid, streams all n points
  in BN=1024 chunks, one-hot hit mask times x/y accumulated in fp64
  (`tl.sum(hit * xv)`), then divides. `cnt == 0` stores nothing —
  the empty cluster keeps its previous centroid by omission.

Centroids ping-pong in device tensors (`cx/cy` updated in place by
the update kernel — each centroid c is written only by program c,
no race). Early stop via `torch.equal(lab, prev)` on the host.

fp64 accumulators in the update match the reference mean arithmetic;
assignment stays fp32 (matches the CUDA reference's fp32 distance
order — labels are exact-match graded).

## Spec harness (`harness/specs2/kmeans-clustering.py`)

fp64 reference loop mirroring the CUDA `cpu_kmeans` exactly (strict
argmin, fp64 means, empty-keep, update-then-break). 9 cases: the
statement example, k=n, k=1, duplicate points (exact ties), far
centroid (empty cluster), one iteration, 3-cluster k=5, moderate
2k k=8, perf shape 2k k=5 ×30 (reduced from 10k — the reference
loops per point).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh kmeans-clustering --skip-cuda
PASS kmeans-clustering (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs.
