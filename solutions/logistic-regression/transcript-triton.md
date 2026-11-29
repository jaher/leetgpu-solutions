# Logistic Regression — Triton transcript (LeetGPU #34)

**Spec**: maximize log-likelihood via Newton/IRLS: g = X^T(p-y),
H = X^T W X (W = diag(p(1-p))), beta -= H^{-1} g until ||d||_inf <
1e-9, cap 100 iters. Tolerance 1e-2 + 1e-2 rel. Perf F=8, n=16; stress
F=128, n=4096.

## Structure

Mirrors the phase-1 CUDA pipeline:

1. `_proba_kernel` — p = sigmoid(X·beta), w = p(1-p), fp64 per sample
   (BLOCK_N=256 lanes, one pass over F features).
2. `_grad_hess_kernel` — one program per feature j; BLOCK_F lanes
   accumulate H[j,:] = sum_i x_ij·w_i·x_i,jj in fp64 while lane 0
   accumulates g[j] = sum_i x_ij·(p_i - y_i).
3. Hessian solve on the **host** with pivoted Gaussian elimination in
   fp64 — deliberately mirroring the harness's `cpu_lr` (see the NaN
   note below). Then beta update + convergence on host, looping to
   100.

## The separable-data NaN semantics (spec-side discovery)

Perfectly separable cases (the n=1/y=1 statement case, small-n hard
labels) drive the MLE to infinity: fp64 sigmoid rounds to exactly 1.0,
w becomes 0, H singular, and the reference's raw elimination divides
0/0 → NaN. The CUDA harness *passes* such cases because its reference
NaNs identically (NaN-vs-NaN comparisons fall through the ±tolerance
check). Consequences adopted here:

- `torch.linalg.solve` RAISES on singular H — wrong semantics; the
  spec2 reference and all solutions use pivoted elimination that
  flows to NaN like `cpu_lr`.
- The spec2 check treats a NaN reference as "the solution must NaN
  too" (same iteration schedule → same NaN point).

Non-separable cases converge in ~8 Newton steps (quadratic
convergence).

## Result

```
== logistic-regression: triton PASS    (all 6 spec cases)
PASS logistic-regression (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh logistic-regression`.
