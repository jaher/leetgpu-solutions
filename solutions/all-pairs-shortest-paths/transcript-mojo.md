# Transcript — all-pairs-shortest-paths (Mojo 1.2.0, max.gpu, GB10)

**Problem (#73, hard):** Floyd-Warshall, same contract.
`relax_kernel` = thread per cell, flat (i, j) decode, one launch per
k on the host. No atomics (each cell has one owner per step), no
sync needed between steps beyond the implicit kernel-boundary
ordering.

## Notes

- The Mojo self-check uses a big-finite stand-in (1e30) for +inf
  instead of IEEE inf: with no negative cycles, path sums never
  approach 1e30, so min-plus order is identical and the fp64 host
  reference (same stand-in) agrees to the tolerance. The Triton/
  PyTorch/spec2 versions use true IEEE inf — also fine, since inf +
  finite = inf and min keeps inf through every step.
- No bugs — the CUDA design's safety argument (row/column k
  unchanged during step k) transferred directly.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/all-pairs-shortest-paths/all_pairs_shortest_paths.mojo
case N= 4  kind= 0  ok (bad  0 )
case N= 1  kind= 1  ok (bad  0 )
case N= 64  kind= 2  ok (bad  0 )
case N= 64  kind= 1  ok (bad  0 )
case N= 128  kind= 3  ok (bad  0 )
case N= 256  kind= 1  ok (bad  0 )
all-pairs-shortest-paths mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh all-pairs-shortest-paths --skip-cuda
PASS all-pairs-shortest-paths (triton:PASS pytorch:PASS mojo:PASS )
```
