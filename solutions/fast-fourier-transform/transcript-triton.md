# Transcript — fast-fourier-transform (Triton, GB10 / sm_121)

**Problem (#39, hard):** 1-D complex FFT, interleaved re/im fp32, N
a power of two up to 262144 (perf shape), no cuFFT — implement the
algorithm. X_k = sum_n x_n exp(-j·2πkn/N). Tolerance 1e-3 abs +
1e-3 rel.

## Design

Iterative Cooley-Tukey DIT, all stages over global memory:

1. `_bitrev_kernel` — one program per 1024 elements, reverse the
   log2(N) index bits, scatter re/im into scratch (separate re/im
   buffers avoid interleaved stride-2 access entirely).
2. `_stage_kernel` — one launch per span (log2(N) launches), one
   program per 1024 butterfly PAIRS: pair p with p+span inside a
   2*span window, `win = i // span`, consecutive threads cover
   consecutive m — coalesced loads/stores.
3. Twiddles exp(-j·π·m/span) computed on the fly in fp64
   (libdevice cos/sin on double), butterflies in fp32.

The in-register reshape-view variant for small stages (one program
holds a 1024-element block, view as (BLK/2span, 2span), u = [:,
:span], v = [:, span:]) fails on reconstruction: `tl.join` APPENDS
an axis instead of concatenating, so (rows, span, 2) can't be
reshaped back to (rows, 2span) element-major — and `tl.cat` is 1-D
only. The global-stage path for all spans keeps the same O(N log N)
and wins on simplicity; each stage is 2N floats of traffic, ~18
launches at the perf shape.

## Bugs hit

1. **Bit-reversal kernel signature** — first draft took one
   interleaved (src, dst) pair but the solve passed four separate
   re/im pointers (`takes 4 positional arguments but 6 were given`).
   Restructured to explicit (sre, sim, dre, dim).

## Spec harness (`harness/specs2/fast-fourier-transform.py`)

fp64 iterative radix-2 reference (validated against `torch.fft` to
1e-9), 9 cases mirroring the CUDA spec: impulse (all-ones output),
all-ones (single spike), N=1 identity, DC, pure cosine (spikes at k
and N−k), random 1024/4096/16384, reduced perf 65536. Tolerance
1e-3 + 1e-3·|X_k| on both re and im.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fast-fourier-transform --skip-cuda
PASS fast-fourier-transform (triton:PASS pytorch:PASS mojo:PASS )
```
