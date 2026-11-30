# 2D FFT — PyTorch transcript (LeetGPU #78)

**Spec**: 2D DFT row-column decomposition; fp64 reference; scaled
tolerance; perf 2048×2048.

## Implementation

`torch.view_as_complex` on the interleaved input, `torch.fft.fft`
along rows (dim=1) then columns (dim=0) — cuFFT's fp32 path, the same
error class the tolerance is scaled for — then `view_as_real` copied
back interleaved. The spec2 reference (fp64 row-then-column torch.fft)
was validated against a manual O(N²) double loop (agreement 5e-15)
before use. All 5 spec cases pass including the 2×2 impulse (all-ones
real spectrum).

## Result

```
== 2d-fft: pytorch PASS                (all 5 spec cases)
PASS 2d-fft (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-fft`.
