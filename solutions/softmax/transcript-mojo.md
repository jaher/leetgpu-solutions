# softmax — Modular Mojo transcript

## Goal

LeetGPU #5 (medium), phase 2, Mojo path: global 1-D softmax on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Three kernels + host folds (no float atomics, no smem — established in
the reduction round): per-block max via strided private-lane scans
(host folds 256 values), per-block exp partial sums (host folds),
normalize with the two scalars. Scalar kernel args (Float32 m, s) pass
by value.

## Development

First try passed — the reduction round's two-kernel template extended
naturally. Worst error 1.5e-11 on the 100k random case (fp32 exp vs
fp64 host reference).

## Verification

`python3 harness/test_phase2.py mojo softmax` → PASS (2 cases: [1,2,3]
→ [0.0900, 0.2447, 0.6652] exact, and a 100,003-element random row vs
host fp64 reference).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the
Triton/pytorch numbers above (0.0286 ms at 500k, 210 GB/s effective).

## Teaching pass

- Scalar args (Float32) are DevicePassable — softmax's m/s pass
  directly, no pointer indirection.
- The host fold of 256 partials between kernels is negligible and keeps
  the device code atomic-free — the same trade the Triton partials
  scheme makes, one level further.
- Global softmax without smem/atomics = 3 launches + 2 tiny folds; the
  structure matches the phase-1 three-pass CUDA kernel conceptually.
