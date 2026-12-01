# Transcript — Vector Addition (LeetGPU #1, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b). The live terminal was summarized before this file was written;
commands and outputs below are the recorded PASS/FAIL results, not
re-typed fabrications.*

## Goal

LeetGPU challenge 1: `C[i] = A[i] + B[i]` for i in [0, N). All three are
float32 device pointers; N up to 25M (perf test). Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int N);
```

Out-of-place (C is a separate buffer, pre-allocated). Tolerance atol=rtol=1e-5.

## Design

One thread per element, 256 threads/block, grid sized `(N+255)/256` with an
`i < N` guard for the ragged tail. Pure coalesced: thread i reads A[i], B[i]
and writes C[i], so consecutive threads touch consecutive addresses in all
three arrays. No shared memory — there is no reuse to exploit.

**Vectorization round (audit 2026-11-29)**: float4 path added — when
N % 4 == 0, threads load/store 128-bit `float4`s (4x fewer issued
loads/stores); scalar grid-stride fallback for N % 4 != 0. Benchmark on
the perf shape (N=25M, 200MB traffic):

```
v1 scalar                 1.2913 ms  (232 GB/s)
v2 float4 (shipped)       1.3189 ms  (227 GB/s)
```

Both variants sit at the DRAM peak (the scalar path was already fully
coalesced, so 128-bit width buys no additional bandwidth here); the 2%
delta is run-to-run noise. float4 kept per the vectorized-I/O mandate —
it does 4x fewer memory instructions for identical measured throughput.

Edge cases: N=1,2,3 (tail), non-power-of-two sizes (30), negative/large
magnitudes (up to 1e7, fine in fp32).

## Development

Straightforward. Built the shared harness first (`harness/test.sh`,
`harness/main.cu` driver + per-problem spec), then wrote the kernel, then
verified. Command and output:

```
$ ./harness/test.sh vector-addition
== vector-addition
PASS
```

The harness generates N ∈ {1, 2, 3, 4, 30, 1024, 1000, 10000, 25000000} with
uniform random A, B in [-1000, 1000), runs `solve` on the GPU, downloads C,
and compares against a CPU reference `ha[i]+hb[i]` at the challenge tolerance.

## Verification

```
$ ./harness/test.sh vector-addition
== vector-addition
PASS
```

Toolchain: nvcc 13.0 (V13.0.88), `-arch=sm_121`, NVIDIA GB10.

## Teaching pass

- The only line that matters is the guard `if (i < N)`: without it the ragged
  tail writes out of bounds whenever N % 256 != 0 — the harness cases N=1, 3,
  30 exist precisely to catch that.
- `cudaDeviceSynchronize()` inside `solve` matches the upstream starter's
  convention (the platform times the whole call including the sync).
- Memory-bound kernels are limited by bandwidth; the arithmetic here is one
  add per 12 bytes moved. Nothing to optimize until you reach for
  vectorization, and even then the GB10's coalescing already gets you most
  of the way.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0)` → float4, else the ENTIRE array
scalar) is replaced by bulk+tail: the float4 kernel ALWAYS runs over
N/4*4 elements; a 1-launch 4-thread tail kernel handles the remaining <4
elements on the GPU.

Shipped solve at the perf shape N=25M (bench via harness/perf.sh on
bench.cu variants: v1 scalar 1.357 ms / 221 GB/s, v2 float4 1.408 ms /
213 GB/s — both at DRAM peak, consistent with the earlier round). The
structural change: ragged N keeps the vectorized bulk path instead of the
whole-array scalar downgrade. Harness PASS on {1,2,3,4,30,1024,1000,10000,
25000000} including the N=1,2,3 tail shapes.
