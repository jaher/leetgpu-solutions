# Transcript — fast-fourier-transform (Mojo 1.2.0, max.gpu, GB10)

**Problem (#39, hard):** 1-D complex FFT, same contract. Two
kernels (bit-reversal, per-span butterflies over separate re/im
device buffers), one thread per butterfly pair, fp32 butterflies.
Host reference: fp64 iterative radix-2 (same algorithm serially).

## Bugs hit

1. **fp64 cos/sin unsupported on this driver path** (the
   adder-transformer #76 lesson, re-hit in a new form): the host
   reference computes twiddle angles in fp64 then evaluates
   `cos(Float32(ang))` — fp32 trig widened back to fp64 (~1e-6
   error, fine at the 1e-3 tolerance). The DEVICE kernel does the
   same in fp32 directly.
2. No other bugs — the bit-reversal swap-guard (`if r > i`) and the
   2*span window decode transferred from the CUDA design cleanly.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/fast-fourier-transform/fast_fourier_transform.mojo
case N= 4  kind= 0  ok (bad  0 )
case N= 2  kind= 1  ok (bad  0 )
case N= 1  kind= 0  ok (bad  0 )
case N= 1024  kind= 2  ok (bad  0 )
case N= 4096  kind= 2  ok (bad  0 )
case N= 16384  kind= 2  ok (bad  0 )
fast-fourier-transform mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fast-fourier-transform --skip-cuda
PASS fast-fourier-transform (triton:PASS pytorch:PASS mojo:PASS )
```
