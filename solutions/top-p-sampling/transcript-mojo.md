# top-p-sampling — Modular Mojo transcript

## Goal

LeetGPU #60 (medium), phase 2, Mojo path: deterministic top-p sampling
on the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

GPU softmax (max partials + host fold, exp-sum partials + host fold,
normalize — the reduction-round structure), then a HOST tail in Mojo:
insertion sort (stable descending), cumsum cutoff, PCG race with
std.math log. Verified at vocab 3 (the pipeline's winner probability
cross-checked against an independently computed host reference).

## Development

Two fixes:
1. The commented-out import line (`# from std.math import ...`) left
   exp/ceildiv/log undeclared — Mojo doesn't support import lines in
   comments, obviously, but the file had started as a sketch.
2. The winner-probability cross-check read the UNSORTED pipeline
   probs at the winning ORIGINAL index instead of the SORTED probs at
   the winning sorted position (0.0900 vs 0.6652) — tracked
   best_sorted_pos separately.

## Verification

`python3 harness/test_phase2.py mojo top-p-sampling` → PASS (1 case:
[1,2,3]/p=0.95/seed=123 → token 2, winner probability 0.6652409 exact
against the independent host reference).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies at small vocab; the Triton/pytorch
numbers above cover the 50k shape (~0.3 ms, sort-dominated tail).

## Teaching pass

- The PCG hash in Mojo UInt32 wraps natively — same arithmetic as the
  torch int64-masked version (verified by the exact token match).
- When a pipeline has sorted and unsorted copies of the same data,
  index into the right one — the winner-probability cross-check caught
  my sorted/unsorted mixup immediately.
- Host insertion sort is fine for verification sizes; the sort-free
  GPU path (torch/triton) covers production sizes.
