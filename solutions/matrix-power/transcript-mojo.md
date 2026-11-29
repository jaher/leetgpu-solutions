# Matrix Power — Mojo transcript (LeetGPU #37)

**Spec**: output = input^P; tol 1e-3; perf N=512, P=3.

## Kernel

`matmul_kernel`: one thread per output cell, fp32 MAC over K (the
conv/argmax scalar pattern — verification sizes are N ≤ 64 so O(N³)
per multiply is microseconds; the 512 perf shape stays CUDA's job).
Binary exponentiation runs on device buffers with a scratch `da`
acting as the multiply target; identity/result start via a host-built
identity upload; each multiply's result is copied back to the
ping-pong buffer.

Self-check: `run_case[n, p]` comptime shapes over the CUDA spec's six
cases, each against a full fp64 binary-exponentiation host reference
(worst 7.3e-4 at N=32/P=7 — inside the 1e-3 bar; fp32 power error
grows with P exactly as the CUDA kernel's does).

## Result

```
case n=2 P=1 ok (worst 0.0)
case n=3 P=2 ok (worst 2.6e-08)
case n=4 P=3 ok (worst 1.6e-07)
case n=8 P=5 ok (worst 1.0e-06)
case n=32 P=7 ok (worst 7.3e-04)
case n=64 P=3 ok (worst 1.3e-05)
== matrix-power: mojo PASS
PASS matrix-power (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh matrix-power`.
