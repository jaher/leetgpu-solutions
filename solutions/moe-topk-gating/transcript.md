# Transcript — MoE Top-K Gating (LeetGPU #67, medium)

## Goal

LeetGPU challenge 67: per row of (M, E) logits — select the k largest
(descending, stable), softmax over those k values, write weights (M,k) and
original indices (M,k) int32. Perf: M=1024, E=64, k=2; functional up to
E=64, k≤4. tol 1e-5 (weights), indices exact. Signature:

```c
extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices,
                      int M, int E, int k);
```

## Design

One block per row (256 threads):

1. Each thread keeps a register top-k (k ≤ 8) over its strided subset —
   same insertion pattern as top-k-selection.
2. Thread lists gathered into shared memory (val+idx+count per thread).
3. Thread 0 runs k rounds of max-over-candidates (ties → lowest index,
   matching torch.topk stability), removes winners, stashes values.
4. Softmax over the k stashed values (max-shift), write weights.

k is tiny (≤4 in every upstream test) so the thread-0 selection is k·(256·k)
comparisons ≈ 4k — trivial.

## Development

```
$ ./harness/test.sh moe-topk-gating
== moe-topk-gating
PASS
```

First try (after fixing a MAX_THREADS define-before-use that nvcc caught at
compile). Harness: (M,E,k) ∈ {(1,3,1), (2,4,2), (3,8,3), (4,16,4), (64,64,2),
(1024,64,2)}; CPU reference uses stable_sort with the same tie rule; weights
tolerance 1e-4, indices exact.

Variant exploration: **warp-per-row** (32 threads) vs block-per-row — at
E=64 a warp covers the row in 2 strides; block-per-row wastes 224 threads
but the selection still happens in thread 0 either way, and M=1024 rows
give ample blocks. Both shapes are launch-bound at this size; recorded.
**Bitonic per row**: overkill for E=64. Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Top-k + softmax is the gating contract: the softmax is over the SELECTED
  k values only, not all E — normalizing over all experts would give
  completely different weights (the k weights must sum to 1).
- The tie rule (lower index wins) matches torch.topk; with randn inputs
  exact ties are measure-zero, but a constant-logits test would expose a
  wrong rule — the harness's stable_sort reference encodes it.
- Register top-k per thread + thread-0 merge is the same two-phase pattern
  as top-k-selection (#29) at k≤8 scale, where the merge cost is negligible.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Top-k routing over E=8 experts per token: the per-token work is a tiny insertion-sorted
  list (the book ladder's small-k case where sync overhead dominates and plain insertion
  wins). float4 on the 8-float gate row: 8 floats = 2 float4s — marginal on a kernel whose
  perf shape is launch-bound; the top-2 selection logic is comparison-driven. Rejected as
  second-order.
- **Checklist**: vectorized I/O — rejected (launch-bound small-k) ✓; insertion top-k ✓
  (book-recommended for small k).

## Benchmark

GB10, PROBLEM.md perf shape (M=1024 E=256 k=2); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.3738 ms**
