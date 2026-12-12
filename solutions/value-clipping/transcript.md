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

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 kernel ALWAYS runs over
N/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements on the GPU.

Bench (perf shape N=100K and the odd N=99,999): new bulk+tail 0.0057 ms
even-N; 0.0075 ms odd-N — launch-overhead-bound at this tiny size (~2 us
second launch); the structural win is ragged N keeping the vectorized bulk
path. Harness PASS on {1,4,16,255,100000,1000}, worst spot-error 0.
bench.cu added.

## Round-24 p05 (2026-12-12, launch-bound family A: the tail launch removed)

Round 24 family A asked whether CUDA graphs could collapse this problem's
launch overhead. **Inapplicable, and the measurement is the finding: a
captured single-kernel graph replay is SLOWER than a raw launch here.**

| what was timed (N=100000, `solve()` = 1 launch) | ms/call |
|---|---|
| `solve()` raw launch | 0.00523 |
| null kernel, raw launch | 0.00166 |
| null kernel, **graph replay** | **0.00177** |

Replay is +6.6% against the launch it replaces. A graph collapses *many*
launches into one submission; with one launch there is nothing to collapse and
the ~0.002 ms is the irreducible per-launch cost a replay still pays.

**The launch share that IS real.** The T59 round recorded 0.0057 ms even-N vs
0.0075 ms odd-N and named the second launch without measuring it. It is
avoidable outright: block 0's first 4 threads fold the <=3 leftovers into the
bulk kernel, so `solve()` is always ONE launch.

| N | shipped (2 launches) | fused (1 launch) | delta |
|---|---|---|---|
| 100000 (even) | 0.0057 | 0.0057 | 0% |
| 99999 (odd) | 0.0078 | 0.0056 | **-28%** |

Best-of-50, bench methodology, 3 runs each; a same-process A/B reproduced the
odd-N win at -18.9% / -23.1% / -18.8%.

**Correctness: bit-identical to the shipped form on all 100 cases** — 20 N
({1,2,3,4,5,7,15,16,17,255,256,257,1000,1024,1027,50000,49999,100000,99999,
1234567}) x 5 bound pairs ({-51.24,39.51}, {-2,2}, {0,100}, {5,5},
{-1e30,1e30}). Clamp is exact so error vs an fp64 reference is 0.0 everywhere,
and max |fused - shipped| = 0.0 exactly. The grid guard is load-bearing:
`(n4+255)/256` is **0** when N < 4, so without `if (blocks == 0) blocks = 1;`
the tail never runs and N in {1,2,3} return zeros — and the harness's smallest
value-clipping case is N=1.

**Scope: size-dependent, does NOT generalize.** The same T59 pattern sits in
sigmoid, relu, leaky-relu, gelu, interleave, rainbow-table, color-inversion and
fused-adamw, all of which bench at >= 0.1 ms where 0.002 ms is <= 2% — below
the 3% gate. Only silu and value-clipping are in the class where the kernel is
smaller than the launch cost.

Harness PASS (cuda leg). Phase-2 legs fail on the unmodified baseline
identically (`/tmp/p2env` absent after the Dec 10 outage) — pre-existing.
