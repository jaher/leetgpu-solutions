# Sparse Matrix-Dense Matrix Multiplication — PyTorch transcript (LeetGPU #75)

**Spec**: C = A·B, A dense-stored with zeros; atol 5e-3 + rtol 1e-5.

## Implementation

`c.copy_(a @ b)` — cuBLAS fp32 (default 'highest' precision). The
harness's skip-zero fp64 reference differs from dense matmul only by
exact-zero terms, so the dense multiply is numerically equivalent.
All 5 spec cases pass including the all-zero-A case.

## Result

```
== sparse-matrix-dense-matmul: pytorch PASS (all 5 spec cases)
PASS sparse-matrix-dense-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-dense-matmul`.
