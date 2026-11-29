# Ordinary Least Squares — Triton transcript (LeetGPU #33)

**Spec**: beta = (X^T X)^{-1} X^T y, X (n,F) full rank, F <= 1000; tol
1e-2 abs + 1e-2 rel (statement-mandated, generous — both sides fp64).
Perf shape F=32, n=32 (tiny); largest tested F=128/n=4096.

## Structure

Mirrors the phase-1 CUDA split:

1. `_gram_kernel` — one program per feature i; BLOCK_N lanes own the
   j >= i upper-triangle entries, accumulating `sum_k X[k,i]·X[k,j]`
   in **float64** (tl.float64 accumulate; fp32 Gram loses ~7 digits),
   plus b[i] = sum_k X[k,i]·y[k] on lane 0. Strided column reads (X is
   row-major) — irrelevant at these sizes.
2. `_mirror_kernel` — upper -> lower triangle (G symmetric).
3. Cholesky solve of G beta = b on the **host** in fp64
   (`torch.linalg.cholesky` + `cholesky_solve` on the downloaded FxF
   system): the GPU work is the O(n·F²) Gram; an F=1000 triangular
   solve is 8MB of transfer and 1.7e8 host flops — both trivial, and
   far simpler than a blocked GPU Cholesky.

## Bug hit (fixed in-session)

The Gram kernel's store mask was `j >= i` only — lanes j >= F stored
past the row end (F=3: addresses 2·3+3..15 → OOB into the b buffer and
beyond), corrupting G[2,2] to -1.37 and making G non-positive-definite
(Cholesky threw). Cases with F == BLOCK_N (F=128) masked the bug since
j < F always held there. Fix: `jmask = (j >= i) & (j < F)`.

## Reference

The spec2 reference re-implements the harness's fp64 normal-equations
+ Gaussian elimination with partial pivoting in torch (verified
against `torch.linalg.lstsq` to 2e-15 before use — torch-verify-first).

## Result

```
== ordinary-least-squares: triton PASS  (all 5 spec cases)
PASS ordinary-least-squares (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh ordinary-least-squares`.
