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

## Round-24 p06 (2026-12-12, launch-bound family A: the tail launch removed)

Round 24 family A asked whether CUDA graphs could collapse this problem's
launch overhead. **The technique is inapplicable, and the measurement that
settles it is worth keeping: a captured single-kernel graph replay is SLOWER
than a raw launch on this part.**

| what was timed | ms/call |
|---|---|
| `solve()` raw launch, N=50000 (1 launch) | 0.00518 |
| null kernel, raw launch | 0.00167 |
| null kernel, **graph replay** | **0.00176** |

Graph replay costs +5.4% against the launch it replaces. A graph collapses
*many* launches into one submission; with one launch there is nothing to
collapse, and the ~0.002 ms is the irreducible per-launch cost that a replay
still pays — plus graph-launch bookkeeping on top.

**What the launch share actually was.** The T59 round recorded 0.0057 ms even-N
vs 0.0077 ms odd-N and attributed the gap to "two launches vs one" without
measuring it. Measured: the odd-N penalty is the *second* launch, and it is
avoidable outright — block 0's first 4 threads fold the <=3 leftovers into the
bulk kernel, so `solve()` is always ONE launch:

| N | shipped (bulk+tail, 2 launches) | fused (1 launch) | delta |
|---|---|---|---|
| 50000 (even, tail never fires) | 0.0056 | 0.0056 | 0% |
| 49999 (odd, tail fires) | 0.0078 | 0.0057 | **-27%** |

Best-of-50, bench methodology, 3 runs each; the odd-N win reproduced at
-19% to -23% in a side-by-side A/B in one process.

**Correctness: bit-identical to the shipped form on all 19 N tested**
({1,2,3,4,5,7,15,16,17,255,256,257,1024,1027,50000,49999,100000,99999,1234567}),
max |fused - shipped| = 0.0 exactly. The grid guard matters: `(n4+255)/256` is
**0** when N < 4, so without `if (blocks == 0) blocks = 1;` the tail work never
runs and N in {1,2,3} return zeros. The harness's smallest silu case is N=1,
so this is a live path, not a hypothetical.

**Scope: this fix is size-dependent and does NOT generalize.** The same T59
bulk+tail pattern sits in sigmoid, relu, leaky-relu, gelu, interleave,
rainbow-table, color-inversion and fused-adamw. All of those bench at >= 0.1 ms
(sigmoid/leaky-relu/gelu 1.6 ms, relu 0.8 ms, rainbow-table 0.13 ms,
fused-adamw 1.9 ms), where a 0.002 ms launch is <= 2% — below the 3% gate. At
50M elements they are DRAM-bound at ~250 GB/s and odd-N is if anything
*faster* than even-N, i.e. the tail launch is not visible at all. Only
silu and value-clipping are in the class where the kernel is smaller than the
launch cost. (color-inversion at its 1023x1023 case is 0.0107 ms and would be
~19%, but it is not in round 24's queue.)

Harness PASS (cuda leg). Phase-2 legs (triton/pytorch/mojo) fail on the
unmodified baseline identically — `/tmp/p2env` is absent after the Dec 10
outage — so that is pre-existing, not a regression.
