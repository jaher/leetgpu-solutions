# Sparse Matrix-Dense Matrix Multiplication — Mojo transcript (LeetGPU #75)

**Spec**: C = A·B, A dense-stored with zeros; atol 5e-3 + rtol 1e-5.

## Kernel

`spmm_kernel`: one thread per (i, j) output cell, fp32 MAC over N with
no zero-skip branch (multiplying by an exact-zero A entry is identical
numerically and cheaper than the branch). Self-check runs the CUDA
spec's four shapes (dense, 30% filled, all-zero A, 40% odd sizes)
against the skip-zero fp64 host reference — all within tolerance.

## Result

```
case 4x8x6 density 100 ok
case 64x128x32 density 30 ok
case 3x5x4 density 0 ok
case 5x7x3 density 40 ok
== sparse-matrix-dense-matmul: mojo PASS
PASS sparse-matrix-dense-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-dense-matmul`.
