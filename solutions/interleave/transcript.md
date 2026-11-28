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
