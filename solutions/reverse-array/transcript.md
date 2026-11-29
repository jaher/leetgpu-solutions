# Transcript — Reverse Array (LeetGPU #19, easy)

*Reconstructed from the session's harness output and git history (commit
2346611).*

## Goal

LeetGPU challenge 19: reverse a float32 array of length N **in place**
(upstream marks `input` as "inout"). Signature:

```c
extern "C" void solve(float* input, int N);
```

Tolerance atol=rtol=1e-5 (pure permutation → exact). Perf test N=25M.

## Design

Thread i swaps `input[i]` with `input[N-1-i]` **only when `i < N-1-i`** —
each pair handled exactly once. 256 threads/block over N threads.

The `i < j` guard is the entire correctness story:
- Without it, threads i and N−1−i both swap → double swap restores the
  original (classic bug, invisible on palindromic test data).
- With `i <= j` it would still be correct (self-swap is a no-op) but the
  strict form skips the middle element's pointless swap.

Odd N: the middle element maps to itself and is untouched — correct.

## Development

```
$ ./harness/test.sh reverse-array
== reverse-array
PASS
```

First try. The harness compares against `h.rbegin(), h.rend()` (reversed
host vector) for N ∈ {1, 2, 3, 4, 15, 16, 255, 1000, 10001, 25000000}. The
odd sizes (1, 3, 15, 255, 10001) exercise the middle-element path; N=1 is
the degenerate self-swap-only case.

## Verification

```
$ ./harness/test.sh reverse-array
== reverse-array
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- In-place swaps must pair threads exactly once. The grid launches N threads
  (not N/2) — half of them do nothing — because computing the effective N/2
  launch count for odd N is where off-by-ones live. Simpler to launch N and
  guard.
- This is bandwidth-trivial (each element read+written once) and the swap is
  the only race-free pattern that needs no synchronization: disjoint pairs,
  no ordering requirements.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar pairwise swap `input[i] <-> input[N-1-i]`.
- **After** (`N % 4 == 0`): view array as n4 float4 blocks; thread i swaps block i with block n4-1-i with all four components reversed (element order flips correctly), plus in-place component reversal for the odd middle block; scalar fallback otherwise.
- **Bug found and fixed during development**: at n4==1 (N=4), i==j for the single block and the swap guard skipped it entirely → N=4 case returned unreversed. Added the `i == j` middle-block branch.
- **Bench** (32M elems in place, 50 iters): v1 scalar **1.285 ms** (209.0 GB/s); v2 float4 **1.239 ms** (216.7 GB/s) — float4 ~4% faster (fewer instructions, reverse-adjacent access pattern stress is identical).
- **Checklist**: vectorized I/O ✓ (float4 with component reversal, `N%4==0`); coalescing ✓ (two streams, start/end); smem tiling n/a; shuffles n/a; tensor cores n/a.
