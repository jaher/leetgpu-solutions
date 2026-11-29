# 3D Convolution — Mojo transcript (LeetGPU #11)

**Spec**: valid 3-D cross-correlation stride 1, fp32, tol 1e-4; perf
shape 256x128x128, kernel 5x5x5.

## Kernel

`conv3d_kernel` (3d_convolution.mojo): one thread per output element
via a 3-D (8,8,4) block, MAC loop over the kernel volume — the direct
3-D analogue of the phase-1 CUDA kernel. Each thread's innermost loop
reads input rows contiguously; the depth/row loops stride by in_r*in_c
and in_c respectively.

Self-check harness: `run_case[id_, ir, ic, kd, kr, kc]` comptime
parameters (the 1.2 rule: no dynamic values in comptime initializers,
so shapes are function parameters) covers the CUDA spec's shapes up to
64x48x40 k=5x5x5, each against a full fp64 host reference. The
256x128x128 perf shape is excluded (the fp64 host loop would be
~4e10 MACs in an interpreter-launched binary); the 64x48x40 case at
7.35e-6 worst exercises the same code path with the same kernel-dim
loop nest.

## Result

```
case 4x4x4 k=1x1x1 ok (worst 0.0)
case 4x4x4 k=4x4x4 ok (worst 4.8e-07)
case 6x5x7 k=2x3x2 ok (worst 5.0e-07)
case 32x32x32 k=3x3x3 ok (worst 1.1e-06)
case 64x48x40 k=5x5x5 ok (worst 7.4e-06)
== 3d-convolution: mojo PASS
PASS 3d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-convolution`.
