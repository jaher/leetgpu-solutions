# Transcript — GELU Activation (LeetGPU #124, easy)

*Reconstructed from the session's harness output and git history (commit
f5cd184).*

## Goal

LeetGPU challenge 124: **exact** GELU (the `approximate="none"` variant):

```
gelu(x) = 0.5·x·(1 + erf(x/√2))
```

float32, out-of-place, N up to 50M. Signature:

```c
extern "C" void solve(const float* X, float* Y, int N);
```

Tolerance atol=rtol=1e-5. This is the tanh-approximation's polar opposite:
the challenge explicitly requires the erf form (`torch.nn.functional.gelu(X,
approximate="none")`).

## Design

Elementwise pattern; `erff` from math.h. The erf argument written as
`X[i] * 0.70710678118654752440f` — **multiply** by 1/√2. (The GEGLU kernel —
see its transcript — initially had this backwards as a divide, a bug this
kernel avoided by learning from that failure; the geglu bug was found by the
harness before either was committed.)

Extremes: x = −50 → erf(−35.4) = −1 exactly in fp32 → gelu = 0·(1−1) = 0
(well-defined); x = +50 → erf = 1 → gelu = x. No hazard.

## Development

```
$ ./harness/test.sh gelu
== gelu
PASS
```

First try (post-geglu fix). Harness: N ∈ {1, 4, 16, 255, 10000, 50000000}
uniform [−10,10), plus fixed extremes {0, 1, −1, 2, 10, −10, 50, −50}. CPU
reference in double `0.5·x·(1+erf(x/√2))`, tolerance 1e-4/1e-4 for the erf
ulp differences.

## Verification

```
$ ./harness/test.sh gelu
== gelu
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Exact GELU vs. tanh GELU differ by up to ~1e-3 in the mid-range (|x|≈2) —
  far above the 1e-5 tolerance. If you submit the tanh form, the grader
  fails you. The `approximate="none"` in the reference is the contract.
- Same lesson as GEGLU: `erf(x * 0.70710678...)` not `erf(x / 0.70710678...)`.
  Writing both kernels in the same session, the second one inherits the
  review of the first.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar exact GELU with `erff`.
- **After**: float4 path when `N % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elements, 50 iters): v1 scalar **1.155 ms** (232.5 GB/s); v2 float4 **1.188 ms** (225.9 GB/s).
- **Verdict**: DRAM-bound (erf is cheap relative to memory); delta is noise. float4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (float4, `N%4==0`); coalescing ✓; smem tiling n/a; shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 kernel ALWAYS runs over
N/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements on the GPU.

Bench (perf shape N=50M and the odd N=49,999,999 that used to take the
whole-array-scalar path): new bulk+tail 1.826 ms (219 GB/s) even-N;
1.803 ms (222 GB/s) odd-N — DRAM-bound (~220 GB/s ceiling with the erf
math), the tail launch is noise. Harness PASS on
{1,4,16,255,10000,50000000}, worst spot-error 1.19e-07 (1 ulp of erff).
bench.cu added (both shapes, spot-check every 99991th element).
