# Gaussian Blur — Mojo transcript (LeetGPU #28)

**Spec**: conv2d SAME padding (k//2), single channel; tol 1e-3; perf
512x512, 7x7.

## Kernel

`blur_kernel` (gaussian_blur.mojo): one thread per output element,
MAC loop over the kernel window with per-index bounds guards (same
structure as the phase-1 CUDA kernel). `run_case[h, w, kh, kw]`
comptime shapes cover the CUDA spec's cases (4x4 k=3x3, 5x7 k=1x1,
8x8 k=5x3 rectangular, 64x64 k=7x7) plus a 33x40 k=4x6 even-kernel
case, each against a full fp64 host reference.

## Bug hit (fixed in-session)

The kernel was correct from the start — the SELF-CHECK's host
reference had the bug: `ph = h // 2` (input height // 2 = 2 for a 4-row
input) instead of `ph = kh // 2` (kernel height // 2 = 1). The case-0
worst error was 1.79 with a telltale pattern: reference values equaled
the kernel's output shifted up a row (want[3,0] == got[2,0] — the
reference window was offset by ph' - ph = 1 row). Fixed the reference
to kh//2; worst dropped to 7.6e-8.

Lesson: when a self-check fails but the kernel output matches an
independent torch computation, suspect the self-check's reference
first — dump per-element (got, want) pairs and look for structural
shifts, not just magnitude.

## Result

```
case 4x4 k=3x3 ok (worst 7.6e-08)
case 5x7 k=1x1 ok (worst 1.5e-08)
case 8x8 k=5x3 ok (worst 4.8e-07)
case 64x64 k=7x7 ok (worst 1.7e-06)
case 33x40 k=4x6 ok (worst 9.2e-07)
== gaussian-blur: mojo PASS
PASS gaussian-blur (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh gaussian-blur`.
