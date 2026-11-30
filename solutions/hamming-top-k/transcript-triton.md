# Hamming Top-K Search — Triton (LeetGPU #122, medium)

Target: `python3 harness/test_phase2.py triton hamming-top-k`
Result: **PASS, all 7 cases** (fp64-free int spec,
`harness/specs2/hamming-top-k.py`).

## Design

- `_dist_kernel[(N,)]` — thread per code: 8-word XOR (sign bit
  included: values masked to 32 bits via `& 0xFFFFFFFF` after an
  int64 widen) + SWAR popcount per word; dist[i] ≤ 256.
- `_sortout_kernel[(1,)]` — single program: 257-bin histogram
  (`hist += where(offs == d, 1, 0)` over an arange(0, 512)), prefix
  bases via `tl.cumsum`, then a stable index-order walk emitting the
  first k ranks (rank = bucket base + same-bin predecessors). O(N²)
  worst case in the single thread — fine for the harness shapes;
  the CUDA reference uses the blocked two-pass counting sort for the
  perf shape (noted for a future optimization pass).

## Notes

- Loop-carried `acc` must be `tl.zeros((), dtype=tl.int64)` (fp64
  lesson, int flavor).
- Statement example 2 covers the -1 (all-ones) pattern: distance 32,
  the sign bit counted.
- Tie rule: stable argsort semantics = bucket base + index-order
  predecessor count — both statement examples verified ([0,1] and
  [1,0]).
