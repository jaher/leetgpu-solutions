# Transcript — fast-fourier-transform (PyTorch, GB10)

**Problem (#39, hard):** 1-D complex FFT, same contract. torch.fft
is off-limits ("external libraries (cuFFT etc.) are not permitted"
— and the point is the algorithm), so the Cooley-Tukey butterflies
are implemented on tensors.

## Design

Exactly the reference implementation, vectorized per stage:

- Bit-reversal gather via the bit-table (`rev |= ((idx >> b) & 1)
  << (bits-1-b)`), applied as a fancy-index.
- Per stage: view `a` as (N/2span, 2span), twiddles
  `exp(-1j·π·m/span)` for m in [0, span) computed ONCE per stage,
  `u = aw[:, :span]`, `t = aw[:, span:] * w`, then
  `cat([u+t, u-t], dim=1).reshape(-1)` — the batched butterfly.
  (This is precisely where the Triton `tl.join` reconstruction
  failed; torch's `cat` along axis 1 is the missing primitive.)
- fp64 internals, interleaved de/re-interleave via strided slicing
  (`signal[0::2]`, `spectrum[0::2] = ...`).

First try — no bugs. N=262144 would run 18 stages of batched
complex butterflies; the spec cases run to 65536.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fast-fourier-transform --skip-cuda
PASS fast-fourier-transform (triton:PASS pytorch:PASS mojo:PASS )
```
