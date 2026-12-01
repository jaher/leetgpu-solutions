# Transcript — Sigmoid Linear Unit / SiLU (LeetGPU #52, easy)

*Reconstructed from the session's harness output and git history (commit
2274ad6).*

## Goal

LeetGPU challenge 52: `y = x · sigmoid(x) = x / (1 + e^(−x))`, elementwise,
float32, out-of-place, N up to 50k (perf). Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

Tolerance atol=rtol=1e-5. Inputs uniform in [−50, 50].

## Design

Elementwise pattern; `expf` from `math.h`. Written as `x / (1 + expf(-x))`
(one exp + one divide) rather than `x * (1 / (1 + expf(-x)))` — one less
rounding step, and numerically equivalent within tolerance.

Overflow behavior: for x = −50, `expf(50) ≈ 5.18e21` — no overflow (fp32 max
~3.4e38), so `x / (1+e^50)` → −1e-20 ≈ 0. For x = +50, `expf(−50) ≈ 2e-22`,
result ≈ 50. No denormal/inf hazard inside the test range; for |x| > ~88 the
exp would hit inf and the division gives ±0 — still the correct limit.

## Development

```
$ ./harness/test.sh silu
== silu
PASS
```

First try. Harness: N ∈ {1, 4, 16, 255, 1024, 50000}, inputs uniform
[−50, 50), CPU reference in double `x / (1 + exp(−x))`, tolerance 1e-5/1e-5.

## Verification

```
$ ./harness/test.sh silu
== silu
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- `x / (1 + e^(−x))` and `x · sigmoid(x)` are the same function; the division
  form saves one multiply and one rounding. For negative x the exp is huge —
  watch for overflow only below x ≈ −88.
- The GPU `expf` (SFU-based fast path) differs from CPU `exp` by a few ulps;
  the 1e-5 relative tolerance absorbs it. If a challenge ever demanded
  bit-exactness against torch, you'd need `--use_fast_math off` and possibly
  double math.

## Vectorization round (audit 2026-11-29)

- **Before** (`v1`): scalar one-thread-per-element SiLU, 256 threads/block.
- **After** (`v2`): float4 path when `N % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elements, 128 MB in + 128 MB out, 50 iters, GB10):
  - `v1` scalar: **1.173 ms** (228.9 GB/s)
  - `v2` float4: **1.184 ms** (226.8 GB/s)
- **Verdict**: bandwidth-bound at DRAM peak; delta is noise. float4 kept per the vectorized-I/O mandate.
- **Technique checklist**: vectorized I/O ✓ (float4, `N%4==0` gate); coalescing ✓; smem tiling n/a (no reuse); warp shuffles n/a; tensor cores n/a; occupancy fine (memory-bound).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 kernel ALWAYS runs over
N/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements on the GPU.

Bench (perf shape N=50K and the odd N=49,999): new bulk+tail 0.0057 ms
even-N; 0.0077 ms odd-N — launch-overhead-bound at this tiny size (two
launches vs one; ~2 us is the second launch). The structural win stands:
ragged N keeps the vectorized bulk path instead of the whole-array scalar
downgrade, which matters when silu is composed into larger graphs. Harness
PASS on {1,4,16,255,1024,50000}, worst spot-error 2.98e-08. bench.cu added.
