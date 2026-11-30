# 2D Jacobi Stencil — PyTorch transcript (LeetGPU #69)

**Spec**: one 5-point iteration, boundary copied; tol 1e-5; perf
8192×8192.

## Implementation

`res = inp.clone()` (boundary), then the interior via four shifted
slices averaged with 0.25 — exactly the reference formula. All 7 spec
cases pass (1×1 and 2×2 have no interior — the clone-only path).

## Result

```
== jacobi-stencil-2d: pytorch PASS     (all 7 spec cases)
PASS jacobi-stencil-2d (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh jacobi-stencil-2d`.
