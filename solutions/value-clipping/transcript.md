# Transcript — Value Clipping (LeetGPU #62, easy)

*Reconstructed from the session's harness output and git history (commit
7b11a42).*

## Goal

LeetGPU challenge 62: `output[i] = clamp(input[i], lo, hi)`, float32,
out-of-place. Signature:

```c
extern "C" void solve(const float* input, float* output, float lo, float hi, int N);
```

lo/hi come in as float scalars (perf: lo=−51.24, hi=39.51, N=100k). Tolerance
atol=rtol=1e-5.

## Design

Elementwise pattern; two comparisons:

```c
float v = input[i] < lo ? lo : input[i];
output[i] = v > hi ? hi : v;
```

Written as sequential clamps rather than nested ternaries/min-max chains to
keep the generated branchless select obvious. NaN input: the upstream tests
don't include NaNs; `x < lo` is false for NaN so NaN would fall through to
the hi-clamp — matching `torch.clamp`'s NaN-propagation is out of scope.

## Development

```
$ ./harness/test.sh value-clipping
== value-clipping
PASS
```

First try. Harness cases include the degenerate `lo == hi == 5.0` (all
outputs exactly 5.0 — catches inverted comparisons) and the perf shape
(−51.24, 39.51) where many inputs from [−100,100) land outside the band on
both sides.

## Verification

```
$ ./harness/test.sh value-clipping
== value-clipping
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- The `lo == hi` case is the best trap in the set: an accidental `min(max(x,
  lo), hi)` written as `max(min(x, hi), lo)` still works, but a swapped
  comparison (`x > lo`) silently clamps everything to hi when lo > most
  inputs. A degenerate band makes both errors visible.
- Clamp order matters for correctness only when lo > hi (undefined in the
  spec; not tested).

## Vectorization round (audit 2026-11-29)

- **Before**: scalar clamp `min(max(x,lo),hi)`.
- **After**: float4 path when `N % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elements, 50 iters): v1 scalar **1.176 ms** (228.2 GB/s); v2 float4 **1.187 ms** (226.1 GB/s).
- **Verdict**: DRAM-bound, delta is noise. float4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (float4, `N%4==0`); coalescing ✓; smem tiling n/a; shuffles n/a; tensor cores n/a.
