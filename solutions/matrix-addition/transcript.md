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
