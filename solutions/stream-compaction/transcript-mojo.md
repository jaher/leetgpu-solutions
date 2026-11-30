# Stream Compaction — Mojo transcript (LeetGPU #72)

**Spec**: keep A[i] > 0, order-preserving; exact; perf N=50M.

## Kernels

- `scan_kernel` — one block per chunk, thread-0 serial inclusive mask
  scan (int32, exact) + per-block totals.
- `scatter_kernel` — CHUNK-CLAMPED (the #44/#48 rule applied from the
  start): per element, positives write `out[incl[i] − 1 + block_off]`.
  Negatives never write, so the pre-zeroed tail contract holds.

Self-check: the CUDA spec's five non-perf shapes against the host
compaction, including the zero-tail check — exact.

Mojo note: HostBuffer indexing requires `Int` — an Int64 loop counter
needs `ho[Int(k)]`.

## Result

```
case n=1 kept=0 ok (bad 0)
case n=2 kept=0 ok (bad 0)
case n=5 kept=3 ok (bad 0)
case n=1000 kept=494 ok (bad 0)
case n=100000 kept=50052 ok (bad 0)
== stream-compaction: mojo PASS
PASS stream-compaction (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh stream-compaction`.
