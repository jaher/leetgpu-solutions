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
three arrays. No shared memory — there is no reuse to exploit. Alternatives
considered: 4-wide vectorized `float4` loads (rejected: unnecessary
complexity for a memory-bound problem that the hardware already coalesces;
may revisit if the perf score matters).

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
