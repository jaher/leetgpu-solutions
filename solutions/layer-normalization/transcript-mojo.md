# layer-normalization — Modular Mojo transcript

## Goal

LeetGPU #113 (medium), phase 2, Mojo path: row-wise LayerNorm on the
GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two kernels (the token-embedding structure, minus the gather):
stats (per-lane sum/sumsq slots, host folds mean/biased-var into
per-row device buffers) and norm (reads this row's mean/inv from the
buffers, applies the affine). 256 lanes stride C.

## Development

One typo fix (invsa→inva in an enqueue_copy); the structure passed
both cases first try — the per-row-parameter pattern is now routine.

## Verification

`python3 harness/test_phase2.py mojo layer-normalization` → PASS (2
cases: the statement example exact ([-1.3416, -0.4472, 0.4472,
1.3416] row 0); 8×257 random vs fp64 host at 4.8e-7).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the
Triton/library number above (1.18 ms at the perf shape, 226 GB/s).

## Teaching pass

- LayerNorm = token-embedding minus the gather: same two-kernel
  stats/norm structure, per-row mean/inv through device buffers.
- The E[x²] − mean² variance from one load pass; rsqrt on the host
  side of the fold.
