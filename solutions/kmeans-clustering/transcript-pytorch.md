# Transcript — kmeans-clustering (PyTorch, GB10)

**Problem (#20, hard):** Lloyd's algorithm, same contract as above.

## Design

Fully vectorized per iteration:

- Assign: `(xd[:, None] - cxd[None, :])² + (yd[:, None] -
  cyd[None, :])²` — one (n, k) fp64 distance matrix — then
  `.argmin(dim=1)`. torch's argmin returns the FIRST minimum, which
  is exactly the CUDA reference's strict-`<` ties-to-lowest-index
  rule.
- Update: fp64 `scatter_add_` of x/y and ones per label, then
  `where(cnt > 0, sx / cnt.clamp(min=1), prev_centroid)` — empty
  clusters keep their centroid, and `clamp(min=1)` guards 0/0
  before the where (the #14 lesson).
- Early stop: `torch.equal(new_lab, lab)`; the update runs before
  the break check (update-then-stop order of the CUDA reference).

Convergence detection on fp64 labels is exact (integer compare) —
no atomics, no device-host round-trip per iteration.

## Spec harness

Same spec as Triton (9 cases, exact labels + 1e-2 centroids).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh kmeans-clustering --skip-cuda
PASS kmeans-clustering (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs.
