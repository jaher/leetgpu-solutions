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
