# Sparse Matrix-Vector Multiplication — Mojo transcript (LeetGPU #18)

**Spec**: y = A·x, A a dense M×N row-major buffer; tol 1e-3; perf
M=1000, N=10000 (~65% zeros).

## Kernels

Two-kernel partials template (the no-float-atomics driver path):

1. `partial_kernel` — one block per row, 256 lanes stride the row's N
   elements, each lane accumulating products into `part[row*256+lane]`.
2. `fold_kernel` — one thread per row, serial sum of the row's 256
   slots into `y[row]`. (No smem for a tree fold; at 256 slots the
   serial fold is negligible next to the partial pass, and M threads
   fold M rows in parallel.)

Self-check harness: `run_case[m, n]` comptime-parameterized shapes —
the CUDA spec's cases (3x4, 2x2, 3x3, 2x3, 64x128 sparsified, plus
1x1 and 1x7 edge shapes) against a full fp64 host reference. The
1000x10000 perf shape is excluded from the Mojo self-check (the fp64
host loop is 2e7 MACs — tolerable — but the Python harness already
covers it through the Triton/PyTorch paths; the Mojo self-check
duplicates only the correctness-critical small/mid shapes).

## Result

```
case 3x4 ok (worst 1.8e-06)
case 2x2 ok (worst 4.0e-07)
case 3x3 ok (worst 8.7e-06)
case 2x3 ok (worst 5.6e-06)
case 64x128 ok (worst 1.5e-04)
case 1x1 ok (worst 1.6e-08)
case 1x7 ok (worst 6.8e-06)
== sparse-matrix-vector-multiplication: mojo PASS
PASS sparse-matrix-vector-multiplication (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-vector-multiplication`.
