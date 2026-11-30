# Stream Compaction — PyTorch transcript (LeetGPU #72)

**Spec**: keep A[i] > 0, order-preserving; exact; perf N=50M.

## Implementation

`sel = a[a > 0]` (boolean-mask indexing preserves order), then
`out[:k] = sel` — the out buffer arrives pre-zeroed and the slice
assignment leaves the tail zeros untouched. Exact. All 5 spec cases
pass.

## Result

```
== stream-compaction: pytorch PASS     (all 5 spec cases)
PASS stream-compaction (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh stream-compaction`.
