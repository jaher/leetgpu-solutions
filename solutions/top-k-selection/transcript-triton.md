# top-k-selection — Triton transcript

## Goal

LeetGPU #29 (medium), phase 2, Triton path: top-k values of an N-array,
largest first, descending (torch.topk semantics), atol=1e-5. Perf
N=50M, k=100.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

k-rounds global argmax + single-index mask: each round = value-max
partials → small-max → first-index partials (host resolves the global
first index among block-firsts) → output slot → mask ONE occurrence by
index. O(k) passes over N; duplicates handled exactly.

## Development

**The duplicate-value mask bug**: the first draft masked ALL elements
equal to the max (`v == s` in the mask kernel) — the all-ties case
[2.0]×50 returned [2, −inf, −inf, …] instead of ten 2.0s. Fixed to
argmax rounds masking exactly one index.

Honest perf note: this structure is O(k·N) — at the 50M/100 perf shape
it's ~100 full passes (the phase-1 one-pass CUDA heap is ~100× faster
there); torch.topk is the perf path and the Triton kernel is the
correctness-verified custom alternative at moderate sizes (1M/10:
0.7 ms vs torch's 0.1 ms).

## Verification

`python3 harness/test_phase2.py triton top-k-selection` → PASS (8
cases: [1,5,3,2,4]/k=3 → [5,4,3], N=1, negatives, the 50-way all-ties
case, 1024/4096/50M random, exact vs topk + descending-order check).

## Benchmarks (GB10, sm_121; N=1M, k=10, 5-run mean)

| variant | time |
|---|---|
| pytorch topk | 0.1 ms |
| triton k-rounds (10 passes) | 0.7 ms |

At N=50M/k=100 the k-rounds scheme is not competitive (recorded);
torch.topk (radix-select) is the honest phase-2 perf path.

## Teaching pass

- Value-equality masks destroy duplicates — selection by VALUE must
  mask by INDEX (one occurrence per round).
- The block-first-index scheme (each block reports its first index
  attaining the max; host takes the min) resolves global ties in the
  lowest-index sense.
- torch.topk's radix-select is the right algorithm for large-N top-k;
  k-rounds argmax is the right SIMPLE correct scheme.
