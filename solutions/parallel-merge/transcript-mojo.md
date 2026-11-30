# Parallel Merge — Mojo transcript (LeetGPU #71)

**Spec**: merge sorted A, B into sorted C, exact, A-first ties.

## Kernels

- `rank_a_kernel` / `rank_b_kernel` — one thread per element; serial
  binary search (lower_bound for A, upper_bound for B) over the other
  array; ranks into an Int64 buffer.
- `scatter_kernel` — one thread per element of the device-concat
  source (built host-side: `enqueue_copy` has no dst_offset parameter
  in this driver path, so the concat buffer is assembled from the two
  host arrays and uploaded once), written to `c[rank]`.

Self-check: the CUDA spec's four non-perf cases (including the skewed
100000×7) against the host merge with the A-first tie rule — exact.

## Result

```
case M=1 N=1 ok (bad 0)
case M=2 N=3 ok (bad 0)
case M=128 N=256 ok (bad 0)
case M=100000 N=7 ok (bad 0)
== parallel-merge: mojo PASS
PASS parallel-merge (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh parallel-merge`.
