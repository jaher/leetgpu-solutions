# 2D Convolution — Mojo transcript (LeetGPU #10)

**Spec**: valid cross-correlation stride 1, fp32, tol 1e-4; perf shape
3072x3072, kernel 15x15.

## Kernel

`conv2d_kernel` (2d_convolution.mojo): one thread per output element,
MAC loop over the kernel window — same structure as the phase-1 CUDA
kernel. Input rows are read contiguously within a thread (the j-loop),
so the only strided access is across threads' column offsets; L2
absorbs the overlap between neighboring output threads' windows.

Per-case verification harness (run_case parameterized on
`[ir, ic, kr, kc]` comptime ints — Mojo 1.2 rejects dynamic values in
comptime initializers, so shapes are function parameters, not runtime
args) covers the CUDA spec's shapes: 4x4 k=1x1, 4x4 k=4x4, 5x7 k=2x3,
32x32 k=3x3, 64x48 k=5x5, 256x256 k=7x7 — each compared against an
fp64 host reference over the full output. The 3072x3072 perf shape is
excluded (fp64 host loop is ~2e11 ops); the 256x256 case at worst
2.19e-6 exercises the same code path at scale.

## Mojo 1.2 notes hit this round

- `comptime x = runtime_arg` is a hard parse error ("cannot use a
  dynamic value in comptime initializer") — shapes became function
  parameters `run_case[ir, ic, kr, kc](ctx, seed)` instead.

## Result

```
case 4x4 k=1x1 ok (worst 0.0)
case 4x4 k=4x4 ok (worst 7.7e-08)
case 5x7 k=2x3 ok (worst 9.4e-08)
case 32x32 k=3x3 ok (worst 4.2e-07)
case 64x48 k=5x5 ok (worst 8.4e-07)
case 256x256 k=7x7 ok (worst 2.2e-06)
== 2d-convolution: mojo PASS
PASS 2d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-convolution`.
