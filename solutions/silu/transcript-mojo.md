# silu — Modular Mojo transcript

## Goal

LeetGPU #52 (easy), phase 2, Mojo path: `out = x * sigmoid(x)` on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-element: `s = 1/(1+exp(-v)); y = v*s`, std.math exp in
the kernel (established by gelu's erf). Block 256. Host reference in
fp64 exp for the check (scaled 1e-4 gate per the gelu lesson — fp32
device vs fp64 host).

## Development

First try passed (worst 5e-7 scaled — much tighter than the gate; the
gelu erf tolerance lesson transferred directly).

## Verification

`python3 harness/test_phase2.py mojo silu` → PASS (2 cases: fixed
pattern incl. ±20 saturation tails, 1,000,003 random in [-10, 10] —
both host-referenced).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's measured pace is the
Triton/library numbers above (232 GB/s fused at 50M; launch-bound at
the real 50k perf shape).

## Teaching pass

- std.math exp + division in a Mojo kernel matches torch sigmoid to
  5e-7 relative — the transcendentAL path is solid.
- SiLU at |x|=20+ saturates to identity/zero — fixed-value cases at the
  tails are the meaningful correctness check (a linear-region-only
  payload would pass a broken sigmoid).
