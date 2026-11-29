# Monte Carlo Integration — Mojo transcript (LeetGPU #35)

**Spec**: result = (b−a)·mean(y); tol 0.01+0.01·|ref|; perf N=10M.

## Kernel

`lane_sums_kernel`: grid = ceil(N/65536) blocks × 256 lanes; each lane
sums 256 strided elements (one fp32 slot per (block, lane)); the host
folds all slots in fp64 and scales by (b−a)/N. No atomics — every slot
has exactly one owner thread, and the fp64 host fold keeps the 10M-
element sum accurate (measured error 1.3e-6 at the perf shape vs the
fp64 reference).

Self-check runs the CUDA spec's four shapes (N=1, 4, 1000, 10M) with
an fp64 host reference over the same samples.

## Mojo notes hit this round

- `ceildiv` needs `from std.math import ceildiv` even when used in a
  comptime grid computation.
- Int/Float64 division needs an explicit `Float64(n)` cast.
- Inline `cond {a} else {b}` expressions (including in print args)
  don't parse in 1.2 — statement `if/else`.

## Result

```
case n=1 ok
case n=4 ok
case n=1000 ok
case n=10000000 ok (err ~1.3e-6)
== monte-carlo-integration: mojo PASS
PASS monte-carlo-integration (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh monte-carlo-integration`.
