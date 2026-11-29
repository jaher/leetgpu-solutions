# Logistic Regression — PyTorch transcript (LeetGPU #34)

**Spec**: Newton/IRLS logistic regression, fp64, tol 1e-2+1e-2 rel;
perf F=8/n=16; stress F=128/n=4096.

## Implementation

Vectorized fp64 IRLS: `p = sigmoid(X@b)`, `g = X.T @ (p-y)`,
`H = (X * w[:,None]).T @ X`, per-step Hessian solve via **pivoted
Gaussian elimination** (`_elim_solve`), beta -= d, break when
`d.abs().max() < 1e-9` (cap 100).

Why not `torch.linalg.solve`: it *raises* `LinAlgError: singular` on
separable-data Hessians where the CUDA reference's raw elimination
flows to NaN (0/0) and the harness passes via NaN-vs-NaN. Matching
the reference's arithmetic semantics (including failure modes) is the
whole game on this problem — the eliminated form is also what the
Triton and Mojo variants share.

All 6 spec cases pass: statement example (converges to [-1.520,
-1.300], gradient ~1e-15 at the optimum), the divergent n=1 case
(both sides NaN), synthetic probabilistic labels, F=64/F=128 hard
labels, perf shape.

## Result

```
== logistic-regression: pytorch PASS   (all 6 spec cases)
PASS logistic-regression (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh logistic-regression`.
