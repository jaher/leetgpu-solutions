# rgb-to-grayscale — Modular Mojo transcript

## Goal

LeetGPU #66 (easy), phase 2, Mojo path: RGB→gray weighted sum on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-pixel, three strided loads (3p, 3p+1, 3p+2), mad chain.
Block 256. Fully established pattern.

## Development

First try passed (fixed-case expected values computed in fp64:
255·0.299 = 76.245 etc., 1e-3 gate for the 1e-5-relative noise on
~150-magnitude outputs).

## Verification

`python3 harness/test_phase2.py mojo rgb-to-grayscale` → PASS (2 cases:
the statement's R/G/B/gray example, 1,000,003 random pixels vs host
reference — worst 0.0).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton number
above (170 GB/s at 16M px).

## Teaching pass

- Weighted 3-channel reduction in Mojo = 3 strided loads + 2 FMAs —
  identical structure to CUDA/Triton; the ×3 stride cost is a memory-
  system property.
- fp64 expected values with a small absolute gate work well for
  bounded-magnitude outputs (pixel values ≤ 255·0.587 < 150).
