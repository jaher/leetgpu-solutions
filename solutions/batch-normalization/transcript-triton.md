# Batch Normalization — Triton transcript (LeetGPU #40)

**Spec**: per-channel batchnorm over (N, C): biased variance, eps
inside sqrt, `out = gamma·(x−mean)/sqrt(var+eps) + beta`; tol 1e-4.
Perf N=5000, C=512. Cases: (1,1), (4,3), (100,16), (5000,512).

## Kernels

1. `_stats_kernel` — one program per channel; 1024 lanes stride the
   column, accumulating x and x² in **fp64** (`tl.float64`); mean and
   biased var computed at the end (`var = E[x²] − E[x]²`), invstd
   stored precomputed. fp64 accumulation keeps N=5000 sums well inside
   1e-4.
2. `_norm_kernel` — one program per row, BLOCK_C lanes; loads
   gamma/beta/mean/invstd vectors and writes the normalized row.

## Result

```
== batch-normalization: triton PASS    (all 4 spec cases)
PASS batch-normalization (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh batch-normalization`.
