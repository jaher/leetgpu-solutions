# Stream Compaction — Triton transcript (LeetGPU #72)

**Spec**: keep A[i] > 0, order-preserving, into out (pre-zeroed; only
out[:k] written); exact. Perf N=50M, ~half selected.

## Structure

Two-kernel prefix-rank scheme (exact integer positions):

1. `_mask_scan_kernel` — per-block INCLUSIVE scan of the 0/1 mask
   (`tl.cumsum` on `(a > 0).to(int32)`) + per-block totals.
2. `_scan_small_kernel` — one block scans the block totals.
3. `_add_off_scatter_kernel` — per element,
   `rank = incl[i] − mask[i] + sp[pid−1]` (exclusive rank); positives
   scatter to `out[rank]`, negatives/padding never write (the tail
   stays zero as the pre-zeroed contract requires).

## Bug hit (fixed in-session)

Spec-arg order: the harness passes `solve(*args)` with the case tuple
`(a, out, n)` — my first signatures were `(a, n, out)` and crashed on
`out[:k] = sel` with a non-tensor. Fixed to `(a, out, n)` in both
files (the convention: the output buffer sits where the case tuple
puts it — always check `specs2/<slug>.py`'s tuple order).

## Result

```
== stream-compaction: triton PASS      (all 5 spec cases)
PASS stream-compaction (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh stream-compaction`.
