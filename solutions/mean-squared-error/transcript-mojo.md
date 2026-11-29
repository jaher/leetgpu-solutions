# mean-squared-error — Modular Mojo transcript

## Goal

LeetGPU #27 (medium), phase 2, Mojo path: `mse[0] = mean((p−t)²)` on
the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-kernel partials scheme (dot-product template): per-block (diff²)
sums into per-lane slots, one-block column reduce, host folds + divides
by n. Fully routine — first try passed.

## Verification

`python3 harness/test_phase2.py mojo mean-squared-error` → PASS (2
cases: [1..4] vs [1.5..4.5] → 0.25 exact; 1,000,003 random pairs in
[−1000, 1000] vs host fp64 at 3.9e-6 relative — well inside rtol=1e-4).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (1.67 ms at 50M, 240 GB/s).

## Teaching pass

- Same template, different reduction body: swap a·b for (p−t)² — the
  two-kernel partials scheme is reduction-body agnostic.
- Squared-error magnitudes (~1e6 at these ranges) keep relative error
  checks honest without floors — the +1.0 floor from dot-product isn't
  needed here.
