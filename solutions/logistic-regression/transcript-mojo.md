# Logistic Regression — Mojo transcript (LeetGPU #34)

**Spec**: Newton/IRLS logistic regression, fp64, tol 1e-2+1e-2 rel.

## Structure

- `proba_kernel` — one thread per sample: fp64 z = X·beta,
  p = sigmoid(z), w = p(1-p).
- `grad_hess_kernel` — one block per feature j (block_dim=f): thread
  jj owns H[j,jj] = sum_i x_ij·w_i·x_i,jj (fp64), thread 0 owns g[j].
- `elim_solve` — host fp64 pivoted elimination (HostBuffer), then the
  beta update host-side: download beta, subtract d, re-upload.
- Self-check: an independent host IRLS (same schedule) computes the
  reference beta per case and compares within 1e-2+1e-2·|ref|; NaN
  reference requires kernel NaN (separable divergence).

Cases: n=8/F=2 (random labels, separable divergence — both NaN),
n=512/F=8 (probabilistic labels +0.3 noise, converges), n=64/F=16
(hard labels, converges with the larger sample count).

## Bugs hit (fixed in-session)

1. **beta/d buffer mixup**: `enqueue_copy(dst=dbeta, src=hg)` (hg
   holding d) overwrote beta before the subtraction — beta stayed 0
   forever. Fix: download beta FIRST, then subtract the host-side d.
2. **Divergent self-check cases**: hard labels on small n are nearly
   separable — IRLS diverges (beta ~ -3853). The CUDA spec's synthetic
   case adds ±0.3 label noise exactly to keep the MLE finite; the
   Mojo self-check cases mirror that (noise parameter on run_case).

## Result

```
case n=8 F=2 mode=1 ok (worst 0.0, bad 0)
case n=512 F=8 mode=0 ok (worst 0.0, bad 0)
case n=64 F=16 mode=0 ok (worst 0.0, bad 0)
== logistic-regression: mojo PASS
PASS logistic-regression (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh logistic-regression`.
