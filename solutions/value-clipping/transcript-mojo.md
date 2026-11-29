# value-clipping — Modular Mojo transcript

## Goal

LeetGPU #62 (easy), phase 2, Mojo path: `out = clamp(x, lo, hi)` on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-element with two predicated branches (lo/hi as Float32
kernel args). Block 256. Fully established pattern — first try passed.

## Verification

`python3 harness/test_phase2.py mojo value-clipping` → PASS (2 cases:
fixed pattern vs comptime constants, 1,000,003 random vs host clamp —
worst 0.0 exact).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton/library
numbers above (227–228 GB/s at 50M, DRAM peak).

## Teaching pass

- Scalar kernel args (Float32 lo/hi) pass through the same
  enqueue_function path as pointers — DevicePassable covers floats.
- The clamping branch order (low first, then high) handles the lo==hi
  degenerate case correctly by construction.
