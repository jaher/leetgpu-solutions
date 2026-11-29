# Ordinary Least Squares — PyTorch transcript (LeetGPU #33)

**Spec**: beta = (X^T X)^{-1} X^T y, tol 1e-2 abs + 1e-2 rel; perf
shape F=32, n=32; largest F=128, n=4096.

## Implementation

`torch.linalg.lstsq(X.double(), y.double())` — QR-based, numerically
stronger than the normal equations; fp64 throughout, so the statement's
generous 1e-2 tolerance has enormous margin (measured agreement with
the fp64 normal-equations reference: ~1e-15). Result `copy_` into the
out buffer.

Pure-library solution; no kernels needed. All 5 spec cases pass
including the statement example and the F=1/n=1 beta = y/x case.

## Result

```
== ordinary-least-squares: pytorch PASS (all 5 spec cases)
PASS ordinary-least-squares (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh ordinary-least-squares`.
