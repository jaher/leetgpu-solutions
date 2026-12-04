# Transcript — Matrix Addition (LeetGPU #8, easy)

*Reconstructed from the session's harness output and git history (commit
2346611).*

## Goal

LeetGPU challenge 8: `C = A + B` for N×N float32 row-major matrices.
Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int N);
```

Out-of-place. Tolerance atol=rtol=1e-5. Perf test N=4096 (16.7M elements).

## Design

Identical structure to vector addition (challenge 1) with `N*N` total
elements: one thread per element, 256 threads/block, guard on the flat index.
Row-major contiguity means the 2D shape is irrelevant to the kernel — the
flat view is exact. No shared memory, no 2D grid needed; a 2D grid would only
add index arithmetic.

Edge cases: N=1 (single element), N=7 (non-power-of-two), values up to 1e7
(large_numbers test) where A+B can hit 2e7 — well within fp32.

## Development

```
$ ./harness/test.sh matrix-addition
== matrix-addition
PASS
```

First try. Harness: N ∈ {1,2,3,4,7,16,32,100,513,4096}, random fills in
[-1000,1000), CPU reference `ha[i]+hb[i]`, tolerance 1e-5/1e-5.

## Verification

```
$ ./harness/test.sh matrix-addition
== matrix-addition
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Recognizing that a 2D problem is flat under the hood is the lesson: the
  kernel never sees a row. The `(N + 255)/256` grid + guard pattern is the
  same as challenge 1 — only the element count changes.
- Very small values (1e-9) and very large (1e7) appear in the upstream tests;
  fp32 addition is exact for these magnitudes relative to the 1e-5 absolute
  tolerance only because the *absolute* error of fp32 at 1e7 is ~1 — the
  upstream tolerance is relative+absolute (atol+rtol·|ref|), so 1e-5·2e7
  dominates. Worth noticing when porting tolerances.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar flat add over N*N.
- **After**: float4 path when `(N*N) % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elements, 128 MB x3 streams, 50 iters): v1 scalar **1.718 ms** (234.4 GB/s); v2 float4 **1.766 ms** (228.0 GB/s).
- **Verdict**: DRAM-bound at peak; delta is noise. float4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (float4, gated on total%4); coalescing ✓; smem tiling n/a; shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (total % 4 == 0)` → float4, else the ENTIRE
matrix scalar) is replaced by bulk+tail: the flat stream is 1-D memory even
though the matrix is 2-D, so the float4 kernel ALWAYS runs over
total/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining
<4 elements on the GPU.

Bench (perf shape 4096x4096 = 16.7M elems and the odd 4095x4095 that used
to take the whole-matrix-scalar path): new bulk+tail 0.927 ms (217 GB/s)
even; 0.897 ms (224 GB/s) odd — DRAM-bound, tail launch is noise. Harness
PASS on {1,2,3,4,7,16,32,100,513,4096}, worst spot-error 2.38e-07. bench.cu
added.

## Efficiency extra pass round 2 (2026-12-04)

bench.cu already shipped. Baseline re-measure: **0.841 ms / 240 GB/s @
N=4096** (88% of the ~273 GB/s GB10 ceiling).

Variant sweep (bench_variants.cu, correctness-gated — bitwise-zero diff
vs A+B on a 997-stride spot check):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (256 thr, plain stores) | 0.8346 (241.2) | baseline |
| v1 __stcs streaming stores | 0.8336 (241.5) | flat (+0.1%, noise) |
| v2 threads=512 | 0.8337 (241.5) | flat (+0.1%, noise) |
| v3 persistent 98 blocks | 0.8757 (229.9) | loses -5% |
| v3b persistent 196 blocks | 0.8759 (229.9) | loses -5% |

**Verdict: documented no-go.** The kernel is at the 3-stream DRAM wall:
241 GB/s of the ~273 GB/s ceiling with a 1:2 read:write mix — the residual
~12% is DRAM bus turnaround (write-allocate/invalidate between the three
streams), not addressable from SM-side code on this part. Streaming-store
hints (st.global.cs via __stcs) change nothing — the L2 is not the
bottleneck at this footprint. Persistent-block designs lose 5% (fewer
read streams in flight). Shipped kernel unchanged.
