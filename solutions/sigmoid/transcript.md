# Transcript — Sigmoid Activation (LeetGPU #68, easy)

*Reconstructed from the session's harness output and git history (commit
f5cd184).*

## Goal

LeetGPU challenge 68: `Y = 1 / (1 + e^(−X))` elementwise, float32, out-of-place,
N up to 50M. Signature:

```c
extern "C" void solve(const float* X, float* Y, int N);
```

Tolerance atol=rtol=1e-5. Perf inputs uniform in [−10, 10]; functional tests
include magnitudes to ±1000.

## Design

Elementwise pattern with `expf`. Range behavior:
- x = −1000: `expf(1000)` = inf → `1/(1+inf)` = 0 ✓ (correct limit)
- x = +1000: `expf(−1000)` = 0 → 1 ✓
- The inf path is well-defined in IEEE; no special-casing needed.

One deviation risk: `__expf` (fast math intrinsic) has ~2 ulp error and —
critically — flushes differently at extremes. The plain `expf` was used to
stay bit-compatible with the 1e-5 tolerance at ±1000 without special cases.

## Development

```
$ ./harness/test.sh sigmoid
== sigmoid
PASS
```

First try. Harness: N ∈ {1, 4, 16, 255, 1024, 10000, 50000000} uniform
[−10,10), plus a fixed extreme case {1000, −1000, 100, −100, 0, 20, −20, 50}
checking the saturation limits explicitly. CPU reference in float.

## Verification

```
$ ./harness/test.sh sigmoid
== sigmoid
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Sigmoid is the canonical "trust IEEE at the extremes" kernel: exp(+big) →
  inf → 1/inf → 0 is the *correct* answer, no branch needed. The explicit
  ±1000 test case exists to punish `__expf` variants that misbehave on
  overflow (some fast-math paths return NaN for exp(inf) edge cases).
- The 50M-element perf shape makes this purely bandwidth-bound; nothing to
  tune.

## Vectorization round (audit 2026-11-29)

- **Before** (`v1`): scalar one-thread-per-element sigmoid, 256 threads/block.
- **After** (`v2`): float4 path when `N % 4 == 0` (128-bit loads/stores, 4x fewer memory instructions); scalar fallback for ragged N.
- **Bench** (32M elements, 128 MB in + 128 MB out, 50 iters, GB10):
  - `v1` scalar: **1.177 ms** (228.0 GB/s)
  - `v2` float4: **1.205 ms** (222.7 GB/s)
- **Verdict**: bandwidth-bound at DRAM streaming peak; delta is noise. float4 kept per the vectorized-I/O mandate.
- **Technique checklist**: vectorized I/O ✓ (float4, `N%4==0` gate); coalescing ✓; smem tiling n/a (zero reuse); warp shuffles n/a; tensor cores n/a; occupancy fine (memory-bound).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 kernel ALWAYS runs over
N/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements on the GPU.

Bench (perf shape N=50M and the odd N=49,999,999 that used to take the
whole-array-scalar path): new bulk+tail 1.846 ms (217 GB/s) even-N;
1.817 ms (220 GB/s) odd-N — DRAM-bound, tail launch is noise. Harness PASS
on {1,4,16,255,1024,10000,50000000}, worst spot-error 5.96e-08. bench.cu
added (both shapes, spot-check every 99991th element).
