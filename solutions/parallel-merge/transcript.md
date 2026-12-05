# Transcript — Parallel Merge (LeetGPU #71, medium)

## Goal

LeetGPU challenge 71: merge two sorted fp32 arrays A(M), B(N) into sorted
C(M+N), exact (atol=rtol=0). Perf: M=N=25M (50M outputs). Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int M, int N);
```

## Design

Co-rank partitioning: each of 1024 blocks owns an equal output slice
[k0, k1); a binary search (`co_rank`) finds how many of the first k0 output
elements come from A (invariant: A[j] ≥ B[k0−j−1] and B[k0−j] ≥ A[j−1]);
the block then two-pointer merges its A-slice and B-slice serially.
O(log M) search + O(chunk) merge per block; deterministic output (values
equal ⇒ either order is correct since the comparison is value-only).

## Development

```
$ ./harness/test.sh parallel-merge
== parallel-merge
PASS
```

First try. Harness: (1,1), (2,3), (128,256), (100000, 7) skewed, and the
(25M, 25M) perf shape; strictly-increasing generated arrays; exact equality
against a serial reference merge.

Variant exploration: 1 thread per output element (each does its own
co-rank + one compare) — co-rank per thread is the same binary search but
the search is O(log) PER ELEMENT (25M×25 searches vs 1024×25) and each
output still needs the partition boundary shared with neighbors; the
block-slice form amortizes the search. **Bitonic/odd-even merge networks**:
overkill for already-sorted inputs. Tensor cores: not applicable. Blocks=1
kernel with 1024 single-thread blocks — occupancy is low (1 thread/block)
but the merge is memory-bound streaming; a multi-thread block version
(thread-parallel merge within a slice) is the known next step, recorded.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Co-rank is THE parallel-merge primitive: it partitions the output so each
  block works independently with no communication. The binary search
  maintains two invariants that define the partition point.
- `A[ia] <= B[ib]` (ties take A) makes the merge deterministic; with
  value-only comparison either choice is correct, but a stable rule makes
  debugging deterministic too.
- Single-thread blocks are acceptable when the per-block work is a long
  serial merge (25k elements per block here) — the memory system is the
  bottleneck, not thread count. The multi-thread merge (each thread takes a
  strided sub-slice after a co-rank refinement) is the next occupancy step.

## Benchmark

GB10, PROBLEM.md perf shape (M=N=25,000,000 sorted); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**5.4814 ms**

## Efficiency sweep round 14 (2026-12-05)

Baseline re-measure: **5.5971 ms** (bench.cu at M=N=25M; 107 GB/s for
the 600 MB 3-stream — far under the wall). The transcript's known next
step (more parallelism in the merge) implemented the cheap way: the
1024 one-thread blocks raised to ~65536 (chunk = total/65536, grid sized
to match). First attempt FAILed the harness (the launch grid was left
at 1024 while the chunk shrank — tail unwritten); grid sizing fixed.
Re-bench: **4.9876 ms (-11%)**. The thread-parallel merge within a
slice remains the deeper redesign; the block-count raise captures most
of the occupancy gap. CUDA harness bar PASS.
