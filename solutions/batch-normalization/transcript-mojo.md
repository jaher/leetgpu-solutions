# Batch Normalization — Mojo transcript (LeetGPU #40)

**Spec**: per-channel batchnorm, biased var, eps inside sqrt; tol
1e-4; perf N=5000, C=512.

## Kernels

- `stats_kernel` — one block per channel; 256 lanes stride the column,
  fp64 x and x² per-lane slots (two c×256 buffers).
- Host fold — per-channel mean and biased var in fp64, invstd with
  eps, uploaded as two small device vectors.
- `norm_kernel` — one thread per element: fp64 affine normalize, fp32
  store.

Self-check runs the CUDA spec's four shapes (up to the 5000×512 perf
shape) against a full fp64 host reference; worst error 2.4e-7.

## Result

```
case n=1 c=1 ok (worst 0.0)
case n=4 c=3 ok (worst 1.1e-07)
case n=100 c=16 ok (worst 2.4e-07)
case n=5000 c=512 ok (worst 2.4e-07)
== batch-normalization: mojo PASS
PASS batch-normalization (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh batch-normalization`.
