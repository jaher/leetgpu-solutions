# 2D FFT — Mojo transcript (LeetGPU #78)

**Spec**: 2D DFT row-column decomposition; fp64 reference; scaled
tolerance.

## Kernels

- `fft1d_rows_kernel` — one thread per row: scalar iterative radix-2
  Cooley-Tukey with bit-reversal pre-permutation, fp32 data with fp32
  cos/sin twiddles widened to fp64 for the complex multiply (fp64
  trig unsupported on GPU — the #76 finding).
- `fft1d_cols_kernel` — one thread per column, same FFT with stride-n
  addressing, ping-ponging into the OTHER buffer pair.

Self-check: 2×2/4×4/8×16/16×32 against a direct O(N²) fp64 DFT host
reference — exact within tolerance (bad 0).

## Bug hit (fixed in-session)

**Column-pass in-place aliasing**: the column kernel read and wrote the
same buffers (bit-reversal destroyed not-yet-read elements) — the 4×4
case failed with 16 bad cells while 2×2 passed (no permutation effect
at N=2... at m=2 the bit-rev is identity). Fix: ping-pong (columns read
the row-output buffers, write the originals), then download the final
pair.

## Result

```
case 2x2 ok (bad 0)
case 4x4 ok (bad 0)
case 8x16 ok (bad 0)
case 16x32 ok (bad 0)
== 2d-fft: mojo PASS
PASS 2d-fft (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-fft`.
