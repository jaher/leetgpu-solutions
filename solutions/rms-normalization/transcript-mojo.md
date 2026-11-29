# rms-normalization — Modular Mojo transcript

## Goal

LeetGPU #50 (medium), phase 2, Mojo path: global 1-D RMSNorm on the
GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two kernels + host fold: per-block sum-of-squares into per-lane slots
(host folds and computes rms with sqrt), then the normalize pass with
`gamma/rms` and `beta` as Float32 scalar args.

## Development

First try passed (worst 2.4e-7 on the 100k case — the scalar-fold
normalize is a pure mad, fp32-clean).

## Verification

`python3 harness/test_phase2.py mojo rms-normalization` → PASS (2
cases: [1..4] → [0.3651, 0.7303, 1.0954, 1.4606] exact; 100,003-element
random vs host fp64 at 2.4e-7).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the
Triton/pytorch numbers above (launch-bound at N=100k).

## Teaching pass

- std.math sqrt on the HOST side of the fold — rms is one scalar, no
  device sqrt needed in the normalize pass.
- The two-kernel template now covers: sum, mul-sum, max, exp-sum,
  square-sum — every reduction-body variant in the medium tier.
