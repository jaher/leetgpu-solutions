# count-array-element — Modular Mojo transcript

## Goal

LeetGPU #43 (medium), phase 2, Mojo path: equality count on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-kernel partials (int32 slots): per-block equality count via
per-lane strided scans, one-block column reduce, host folds 256.
K passes as a UInt32 scalar arg.

## Development

First run passed but the large case was WEAK (count 0 == host 0 — K
absent from the payload). Strengthened: inject K=4242 at every 997th
position and compute the host count FROM THE FINAL ARRAY — the first
attempt counted K=501010 before injection, then overwrote some of
those positions (1011 vs 1004 mismatch, teaching the "count from the
final state" rule).

## Verification

`python3 harness/test_phase2.py mojo count-array-element` → PASS (2
cases: [1,2,3,4,1]/K=1 → 2 exact; 1,000,003 random with 1003 injected
K values → 1011 == host 1011).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (1.68 ms at 100M, 238 GB/s).

## Teaching pass

- Expected values must be computed from the FINAL test data, not
  incrementally during construction — the injection overwrote positions
  the early count had already tallied (an off-by-injection bug in my
  own reference, caught by the mismatch).
- UInt32 comparison against a scalar K arg — the count body is one
  branch, predicated cleanly.
