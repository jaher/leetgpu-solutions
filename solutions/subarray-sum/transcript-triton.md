# Subarray Sum — Triton transcript (LeetGPU #47)

**Spec**: output[0] = sum input[S..E] inclusive, int32 exact (the perf
range sums < 2^31 by construction: values [1,11] over ~98M terms).
Perf N=100M, S=17651, E=98765431.

## Kernel

`_partial_kernel`: per-block masked sums over the [S, E] window
(addresses `s + pid*BLOCK + arange`, mask `offs <= e`) into an int32
partials vector; host `part.sum()` fold; `out.fill_`. Exact —
int32 adds throughout (no overflow by the spec's construction).

## Result

```
== subarray-sum: triton PASS           (all 6 spec cases)
PASS subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh subarray-sum`.
