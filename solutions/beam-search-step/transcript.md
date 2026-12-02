# Transcript — Beam Search Step (LeetGPU #98, medium)

## Goal

LeetGPU challenge 98: one decoding step of beam search. Per batch b,
candidates `cand[k,v] = beam_scores[b,k] + token_logprobs[b,k,v]`; keep the
top K over all K·V candidates (descending); write new scores, parent beam
(flat idx / V), token (idx % V). All candidate scores distinct per batch
(upstream guarantee). Perf: B=16, K=8, V=50000 → 6.4M candidates/batch.
Scores tol 1e-5, indices exact. Signature:

```c
extern "C" void solve(const float* beam_scores, const float* token_logprobs,
                      float* new_beam_scores, int* parent_beam_indices, int* next_tokens,
                      int B, int K, int V);
```

## Design

One block per batch (256 threads), two phases:

1. Each thread scans its strided ~1562 candidates keeping a register top-K
   (K ≤ 8; insertion like top-k-selection).
2. Thread candidates pooled in shared memory (val + flat index + count per
   thread); thread 0 runs K rounds of max-over-pool + removal, writing
   score/parent/token per round.

Thread-0 merge cost: K rounds × 256 threads × K entries = 16k compares —
trivial next to the 6.4M candidate scan.

## Development

```
$ ./harness/test.sh beam-search-step
== beam-search-step
PASS
$ ./harness/multiarch.sh beam-search-step
== beam-search-step: sm_90 OK
== beam-search-step: sm_100 OK
```

First try. Harness: the eight upstream shapes incl. K=1, V=2 (K=V corner),
V=1003 (odd), V=10000, and the perf shape (16,8,50000); CPU reference
sorts all K·V candidates per batch descending; score tolerance 1e-4,
indices exact.

Variant exploration: a **per-batch bitonic sort of all K·V candidates**
would need 6.4M × 8 B shared/global staging per batch — rejected vs the
top-K selection (only K survivors matter). **Per-thread threshold pre-filter**
(insert only if > current K-th) is exactly what the register insertion
does. The thread-0 merge is the same tournament pattern as top-k-selection
(#29) at pool scale 2048 — cross-referenced. Tensor cores: not applicable.

## Teaching pass

- Top-K over K·V candidates with K ≤ 8: per-thread register lists + one
  serial merge beats sorting; the merge cost is K² per pool element vs
  O(N log N) for a full sort.
- The candidate decode (k = idx/V, v = idx%V) maps straight to the
  outputs; the upstream guarantee of distinct scores makes the selection
  order unambiguous — with ties, a tie-break rule would be needed (the
  topk challenge #29 covers that case).
- One block per batch keeps everything in shared memory; B=16 blocks is
  low occupancy but the kernel is a 6.4M-element scan per block —
  bandwidth-bound, not occupancy-bound.

## Benchmark

GB10, PROBLEM.md perf shape (B=16 K=8 V=50000); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**1.9795 ms**
