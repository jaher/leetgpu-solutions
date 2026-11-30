# Sparse Matrix-Dense Matrix Multiplication — Triton transcript (LeetGPU #75)

**Spec**: C = A·B, A dense-stored (M,N) with zeros (nnz informational),
B dense (N,K). atol 5e-3 + rtol 1e-5. Perf M=4096, N=2048, K=512, A
~67% zeros.

## Kernel

`_spmm_kernel`: one program per (A row i, K-column block of 128); the
N loop strides BK=32, loading the A row segment (av, (BK,)) and the B
row block (bv, (BK, BLOCK_K)) and accumulating
`tl.sum(av[:, None] * bv, axis=0)`. A's zeros multiply in as exact
zeros — numerically identical to the harness's skip-zero reference
(adding 0.0 to an fp64 accumulator changes nothing), so no branch or
compaction pass is needed. Grid = (m, ceil(k/128)).

All 5 spec cases pass (statement example, fully dense, 70% sparse,
all-zero A, odd sizes).

## Result

```
== sparse-matrix-dense-matmul: triton PASS (all 5 spec cases)
PASS sparse-matrix-dense-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-dense-matmul`.
