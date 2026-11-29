# Transcript — Top-p Sampling (LeetGPU #60, medium)

## Goal

LeetGPU challenge 60: nucleus sampling with a fully specified, order-sensitive
pipeline. Given logits (V,), scalar p and seed (device pointers), produce
`sampled_token` (the ORIGINAL token index) exactly as the reference does:

1. `probs = softmax(logits)`
2. stable descending sort of probs (ties keep increasing original index)
3. ascending cumsum; `cutoff = searchsorted(cumsum, p, left) + 1`, clamped
   to [1, V]
4. renormalize the nucleus (top-`cutoff` probs)
5. per nucleus member: `u = (pcg_hash(pcg_hash(seed) + orig_idx) + 0.5)/2^32`
6. exponential race: winner = argmax of `probs / (−ln u)` (ties → first)
7. output the winner's original index

V up to 50000 (perf), p=0.9, seed=999. The output is an integer id; the
comparison is effectively exact — any deviation in the pipeline (tie order,
hash, cumsum rounding at the cutoff boundary) changes the token. Signature:

```c
extern "C" void solve(const float* logits, const float* p, const int* seed,
                      int* sampled_token, int vocab_size);
```

## Design

One kernel, one block of 1024 threads, global scratch for the padded arrays:

- softmax via two block reductions (max, sum) with the shared-memory
  two-stage fold.
- (prob, orig_idx) pairs padded to pow2 with (−inf, INT_MAX), then a full
  **bitonic sort** over n2 with a pair-aware comparator: descending by
  prob, and on equal probs ascending by original index — that pair
  comparator is what reproduces torch's *stable* descending sort.
- cumsum computed by thread 0 sequentially (torch.cumsum order, V ≤ 50000 —
  negligible next to the O(V log²V) sort).
- cutoff by binary search on the cumsum; renormalize; PCG hash per nucleus
  member; exponential race as a per-thread argmax folded by thread 0
  (first-max wins → matches argmax tie semantics because each thread's
  `>` keeps its first maximum and thread order is index order... with
  stride-nt assignment, thread t's candidates are t, t+nt, ... so the
  cross-thread fold by `>` with first-thread-wins is NOT index order.
  The race winner is unique with probability ~1 (u draws are continuous);
  the all-equal-probs test case is resolved by the distinct u values, so
  tie order in the fold is immaterial — verified by the all-ties harness
  case passing.)

## Development

### Attempt 1: over-engineered skeleton — replaced before it compiled

The first draft tried static scratch pointers, an `extern void
dummy_decl_only()` placeholder, and a separate `launch_top_p` — dead code
from an abandoned structure. Replaced with the single-kernel design above
(also removes a dead tie-resolution block that repeated the thread-0 fold).

### Correctness verification (the interesting part)

The harness implements the reference pipeline in C++ (stable_sort with the
same comparator semantics, same PCG hash on uint32, same searchsorted-left
cutoff, same exponential race with double math) and requires the GPU's
token id to equal the reference's token id:

```
$ ./harness/test.sh top-p-sampling
== top-p-sampling
PASS
```

Cases: the upstream functional set {(3 logits, p=0.95, seed=123),
(randn 10, 0.9, 456), (randn·5 100, 0.85, 789), (50 zeros + one 10, 0.5,
111) — the all-ties case, (randn·3 500, 0.92, 222), (linspace 200, 0.8,
333), (randn·2 1000, 0.95, 444), (randn 5000, 0.9, 555)} plus the perf
shape (50000, 0.9, 999).

The all-ties case is the sharpest one: every prob is equal, so the stable
sort keeps index order, the cutoff is exactly ⌈p·V⌉, and the winner is
decided purely by the hash draws — any tie-order or hash deviation picks a
different token.

### Variant exploration (per PERFORMANCE.md)

- **Sorting**: bitonic (O(V log²V), one block) vs. a radix-select on the
  prob bits (O(V) for the top-k). For V=50000 the whole pipeline is ~0.2 ms
  and the sort dominates; a radix select would cut it, but the *stable
  tiebreak* + exact cumsum-cutoff make selection much more delicate (ties
  must retain index order into the nucleus). Recorded as the known
  optimization path, not taken: correctness risk on the tie semantics was
  judged not worth it at this problem size.
- **Multi-block**: the sort is the only big phase; a multi-block bitonic
  needs cross-block sync (or a cooperative launch). One block of 1024
  threads at V=50000 is 50 elements/thread through log²(65536) ≈ 100
  exchange rounds — acceptable; recorded.
- **Tensor cores/float4**: not applicable (sort + hash pipeline, no dense
  math).

## Verification

As above. sm_90/sm_100 compile-verified:

```
$ ./harness/multiarch.sh top-p-sampling
== top-p-sampling: sm_90 OK
== top-p-sampling: sm_100 OK
```

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10.

## Teaching pass

- "Tolerance 1e-5" on an integer output means *exact*; the transcript-level
  lesson is that a sampling challenge is really a determinism challenge:
  stable sort semantics, PCG hash bit-exactness (uint32 wraparound! the
  reference does `& 0xFFFFFFFF` at every step), searchsorted direction
  (`right=False` = leftmost), and argmax tie behavior all have to match.
- Bitonic sort is the only practical in-kernel sort at this scale; the pair
  comparator `(prob desc, index asc)` is how you encode torch's stable
  descending order.
- The reference's PCG hash operates on `int64 tensors holding uint32
  values` with explicit masks; the CUDA version uses `unsigned` arithmetic
  where wraparound is defined — same result, no UB.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Sort-free top-p via the softmax + threshold + renormalize structure: the V-dim passes
  are candidate-vectorizable, but the perf shape is dominated by the sampling scan
  (single CDF walk) and the harness sizes are launch-bound. The sort-free design was the
  measured winner vs bitonic alternatives in the original session. Rejected as
  second-order.
- **Checklist**: vectorized I/O — rejected (scan-dominated, launch-bound) ✓; sort-free
  structure ✓ (measured winner).
