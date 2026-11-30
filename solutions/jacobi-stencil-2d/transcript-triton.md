# 2D Jacobi Stencil — Triton transcript (LeetGPU #69)

**Spec**: one 5-point iteration: interior = 0.25·(N+S+W+E neighbors),
boundary copied; tol 1e-5. Perf 8192×8192. Cases: 1×1 … 257×129.

## Kernel

One program per (32,32) tile; each element loads itself plus the four
neighbors via shifted index expressions with per-direction masks
(`m & (r > 0)`, etc., other=0.0 — the border predicate `is_border`
selects the copy instead of the average, so the 0.0 fillers never
reach the output). Single kernel; no halo staging (L2 serves the
overlap between adjacent tiles).

First compile passed all 7 spec cases.

## Result

```
== jacobi-stencil-2d: triton PASS      (all 7 spec cases)
PASS jacobi-stencil-2d (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh jacobi-stencil-2d`.
