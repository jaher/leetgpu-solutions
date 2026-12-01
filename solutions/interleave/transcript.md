# Transcript — Interleave Arrays (LeetGPU #63, easy)

*Reconstructed from the session's harness output and git history (commit
7b11a42).*

## Goal

LeetGPU challenge 63: interleave two float32 arrays of length N into an
output of length 2N: `output = [A[0], B[0], A[1], B[1], ...]`. Signature:

```c
extern "C" void solve(const float* A, const float* B, float* output, int N);
```

Out-of-place. Tolerance atol=rtol=1e-5. Perf: N=25M each → 50M outputs.

## Design

One thread per element pair: thread i writes `output[2i] = A[i]` and
`output[2i+1] = B[i]`. 256 threads/block over N threads.

The write pattern is *not* fully coalesced: consecutive threads write
consecutive pairs, so a warp writes 64 consecutive floats in two 32-float
transactions — two fully-coalesced 128-byte stores per warp, actually fine
(modern HW splits it). The alternative (one thread per output element with
`i < N ? A[i] : B[i-N]`, output[i] = i%2 ? B[i/2] : A[i/2]) reads with a
divergent source but writes perfectly coalesced; both are equivalent at this
scale. Chose the pair form for clarity.

## Development

```
$ ./harness/test.sh interleave
== interleave
PASS
```

First try. Harness: N ∈ {1, 2, 3, 16, 255, 1000, 25000000}; reference builds
`ref[2i] = A[i], ref[2i+1] = B[i]` on the host; tolerance 1e-5. N=1 checks
the minimal two-element output.

## Verification

```
$ ./harness/test.sh interleave
== interleave
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Strided writes (stride 2) look "uncoalesced" but at 4-byte elements a warp
  still covers 2×128B lines contiguously — the hardware's transaction
  splitting makes this a non-issue. The lesson: check the *transaction
  pattern*, not the stride.
- The output index arithmetic `2i`/`2i+1` is the only failure point; the
  harness's odd-N cases (1, 3, 255) catch an off-by-one in the second
  stream.

## Vectorization round (audit 2026-11-29)

- **Before**: each thread wrote 2 scattered floats (out[2i], out[2i+1]) — 2 store instructions per thread, though still fully coalesced at warp level (consecutive threads write consecutive pairs).
- **After**: float4 path when `N % 4 == 0`: each thread loads A[i]/B[i] as float4 and writes two consecutive float4s holding the interleaved pairs (a.x,b.x,a.y,b.y | a.z,b.z,a.w,b.w); scalar fallback otherwise.
- **Bench** (32M elems/array: 256 MB read + 256 MB write, 50 iters): v1 scalar **2.387 ms** (224.9 GB/s); v2 float4 **2.378 ms** (225.7 GB/s).
- **Verdict**: tie at DRAM peak; float4 kept per mandate (4x fewer issued instructions; identical throughput).
- **Checklist**: vectorized I/O ✓ (float4, `N%4==0`); coalescing ✓ (both paths); smem tiling n/a; shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 path (4 A + 4 B elements per
thread, two consecutive float4 stores) ALWAYS runs over the first N/4*4
elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements (their output at 2*(n4*4) onward stays 8B-aligned, so the scalar
tail stores are still cheap). Ragged N no longer downgrades the whole
array to scalar.

Bench (perf shape N=25M and the ragged N=24,999,999): new bulk+tail
1.816 ms (220 GB/s) even-N; 2.027 ms (197 GB/s) ragged-N — the ragged
shape's tail writes (8-byte stores at an odd float4 boundary) cost some
bandwidth, but the alternative was the ENTIRE array at scalar width.
Harness PASS on {1,2,3,16,255,1000,25000000}, worst spot-error 0.
bench.cu added.
