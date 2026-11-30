# 2D Jacobi Stencil — Mojo transcript (LeetGPU #69)

**Spec**: one 5-point iteration, boundary copied; tol 1e-5; perf
8192×8192.

## Kernel

`jacobi_kernel`: one thread per element, per-neighbor bounds guards,
border predicate selects copy vs 0.25·average (the phase-1 CUDA
structure). Self-check runs the CUDA spec's seven shapes against an
fp64 host reference — worst 7.5e-8.

## Result

```
case 1x1 ok (worst 0.0)
case 2x2 ok (worst 0.0)
case 3x3 ok (worst 0.0)
case 5x7 ok (worst 3.0e-08)
case 16x16 ok (worst 6.0e-08)
case 64x48 ok (worst 7.5e-08)
case 257x129 ok (worst 7.5e-08)
== jacobi-stencil-2d: mojo PASS
PASS jacobi-stencil-2d (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh jacobi-stencil-2d`.
