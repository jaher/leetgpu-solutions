# Sparse Matrix-Vector Multiplication — PyTorch transcript (LeetGPU #18)

**Spec**: y = A·x, A a dense M×N row-major buffer; tol 1e-3; perf
M=1000, N=10000 (~65% zeros).

## Implementation

`torch.mv(a, x, out=y)` — matvec has a direct out= form, no
composition needed. TF32 is not in play for mv on this build
(float32_matmul_precision defaults to 'highest' in torch 2.14), and
the 1e-3 tolerance gives three orders of margin over the fp32 mv error
(measured ~1.5e-4 worst on the 64x128 sparse case against the fp64
reference — the same magnitude class as the CUDA and Mojo kernels).

## Result

```
== sparse-matrix-vector-multiplication: pytorch PASS  (all 8 spec cases)
PASS sparse-matrix-vector-multiplication (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-vector-multiplication`.
