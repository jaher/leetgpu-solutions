# Transcript — Matrix Copy (LeetGPU #31, easy)

*Reconstructed from the session's harness output and git history (commit
2274ad6).*

## Goal

LeetGPU challenge 31: copy an N×N float32 matrix, `B = A`. Signature:

```c
extern "C" void solve(const float* A, float* B, int N);
```

Out-of-place. Tolerance atol=rtol=1e-5 (exact copy). Perf test N=4096.

## Design

Flat copy of N² elements — identical to vector addition's structure. The 2D
shape is a red herring; the starter even flattens (`total = N*N`). 256
threads/block, guard on the flat index.

An alternative is `cudaMemcpyAsync(B, A, N*N*4)` — legal within solve() and
probably faster (uses the copy engine). The kernel form was kept for
uniformity with the rest of the set and because the challenge is explicitly
about writing a kernel; noted here as the pragmatic alternative.

## Development

```
$ ./harness/test.sh matrix-copy
== matrix-copy
PASS
```

First try. Harness: N ∈ {1,2,3,16,100,511,4096}, random fills, byte-exact
comparison via compare_f at 1e-5.

## Verification

```
$ ./harness/test.sh matrix-copy
== matrix-copy
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- A copy is the purest bandwidth benchmark: 2×N²×4 bytes moved, zero math.
  The kernel version is limited purely by DRAM throughput; the tail guard is
  the only correctness risk (511 is not divisible by 256).
- When a challenge's kernel does no computation, ask whether a library call
  (`cudaMemcpy`) would do — here the answer is yes, but the pedagogical
  contract of the challenge (write a kernel) favors the kernel.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar flat copy over N*N.
- **After**: float4 path when `(N*N) % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elems, 128 MB read + 128 MB write, 50 iters): v1 scalar **1.155 ms** (232.5 GB/s); v2 float4 **1.220 ms** (220.0 GB/s).
- **Verdict**: DRAM-bound; delta noise. float4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (float4, total%4 gate); coalescing ✓; smem tiling n/a (no reuse); shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (total % 4 == 0)` → float4, else the ENTIRE
matrix scalar) is replaced by bulk+tail: the flat stream is 1-D memory even
though the matrix is 2-D, so the float4 kernel ALWAYS runs over
total/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining
<4 elements on the GPU.

Bench (perf shape 4096x4096 and the odd 4095x4095 that used to take the
whole-matrix-scalar path): new bulk+tail 0.619 ms (217 GB/s) even;
0.582 ms (230 GB/s) odd — DRAM-bound, tail launch is noise. Harness PASS
on {1,2,3,16,100,511,4096}, worst spot-error 0. bench.cu added.
