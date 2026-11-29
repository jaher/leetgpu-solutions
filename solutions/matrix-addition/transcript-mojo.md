# matrix-addition — Modular Mojo transcript

## Goal

LeetGPU #8 (easy), phase 2, Mojo path: `C = A + B` on the GB10 via a
Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Flat one-thread-per-element add (the vector-addition kernel on N²
elements). Block 256. Fully established template — first try passed.

## Verification

`python3 harness/test_phase2.py mojo matrix-addition` → PASS (3 cases:
2×2, odd 517×517, 1000×1000 — worst 0.0 exact).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the
Triton/pytorch numbers above (226–228 GB/s at 4096², DRAM peak).

## Teaching pass

- The phase-2 Mojo template is now fully routine: LCG payload → device
  buffers → enqueue → host compare, no language surprises for the
  fourth consecutive elementwise problem.
