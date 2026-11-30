# Transcript — kmeans-clustering (Mojo 1.2.0, max.gpu, GB10)

**Problem (#20, hard):** Lloyd's algorithm, same contract. Two
kernels per iteration, atomic-free:

- `assign_kernel` — one thread per point, scalar k-scan, strict `<`
  argmin. The `changed` flag is a device Int written with a plain
  conditional store — duplicate writes of the SAME value 1 are
  benign (the fused-logit #121 `seen` pattern), so no atomics.
- `update_kernel` — one thread per centroid, streams all n points
  with fp64 accumulators, divides when count > 0 (empty keeps its
  previous centroid by omission).

Host loop: zero the changed flag (enqueue_copy of a zeroed host
int), assign, update, copy the flag back, sync, break on 0. The
update runs every iteration including the no-change one.

## Bugs hit

1. **`comptime k = K`** — a comptime binding cannot take a runtime
   parameter (`cannot use a dynamic value in comptime initializer`);
   only the `N: Int` comptime parameter is comptime-able, K/MIT stay
   plain `var`.
2. **Int32/Int mismatches** (three sites): `rlab[i] != best` (Int32
   buffer vs Int loop var), the same comparison inside the assign
   kernel (`old != best`), and `sx[rlab[i]]` (Int32 used as an index).
   Casts at every boundary — the recurring Mojo dtype-discipline
   rule.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/kmeans-clustering/kmeans_clustering.mojo
case N= 4  k= 2  mit= 10  kind= 0  ok (bad  0 )
case N= 64  k= 2  mit= 10  kind= 1  ok (bad  0 )
case N= 256  k= 3  mit= 10  kind= 2  ok (bad  0 )
case N= 1000  k= 5  mit= 30  kind= 2  ok (bad  0 )
kmeans-clustering mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh kmeans-clustering --skip-cuda
PASS kmeans-clustering (triton:PASS pytorch:PASS mojo:PASS )
```
