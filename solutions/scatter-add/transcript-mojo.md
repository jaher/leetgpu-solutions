# scatter-add — Modular Mojo transcript

## Goal

LeetGPU #125 (medium), phase 2, Mojo path: row-scatter-add on the GB10
via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Gather-style inversion (no atomics in this driver path): one BLOCK per
OUTPUT row; 256 lanes stride the D columns; each lane walks ALL N
source indices, accumulating matches into its column. O(M·N) total
reads — correctness-first; verified at reduced sizes.

## Development

First try passed (the lane-per-column-stride structure is the
established template; the index walk is the only new element).

## Verification

`python3 harness/test_phase2.py mojo scatter-add` → PASS (2 cases: the
statement's 4×2/[0,2,0,1]/M=3 example exact; a 20003×32→503 random
case vs host accumulation — 0 mismatches).

## Benchmarks (GB10, sm_121; host clock)

The gather kernel is O(M·N) — not benchmarked at the perf shape (the
Triton/pytorch numbers above are the reference: ~106 GB/s, atomic-bound).

## Teaching pass

- Scatter without atomics inverts to gather: swap the parallel axis to
  the OUTPUT rows and accept the O(M·N) index scan — correct and
  verifiable, with the honest structural note in place of a perf
  claim.
- UInt32 index buffers again carry the int32 labels (non-negative by
  the spec).
