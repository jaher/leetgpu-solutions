# 1d-convolution — Modular Mojo transcript

## Goal

LeetGPU #9 (easy), phase 2, Mojo path: cross-correlation VALID on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-output with a 4-wide unrolled k-loop (4 accumulators,
bounds-guarded tail) — the matrix-multiplication contraction pattern
applied to the 1-D window sum. Block 256.

## Development

One parse fix: `comptime(n_out // 2000 + 1)` as a range STEP fails
("cannot use a dynamic value in call argument") — a runtime stride needs
a while loop with manual increment, not a comptime-wrapped range.

## Verification

`python3 harness/test_phase2.py mojo 1d-convolution` → PASS (2 cases:
the statement's [1..5]×[1,0,−1] → [−2,−2,−2] exact, and a 300k×257
random case vs host spot-check at 2.8e-6 scaled error). Harness note:
the .mojo filename must match `<slug_underscored>.mojo`
(1d_convolution.mojo — the harness's name derivation doesn't special-
case leading digits).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton number
above (2.05 ms at the perf shape — the library path is 23 ms).

## Teaching pass

- Mojo range() steps must be comptime — runtime strides need while
  loops (or precompute the stride into a var and increment manually).
- The 4-accumulator contraction loop transfers from matmul to any
  dot-product-shaped reduction (conv, GEMV) — same register-reuse
  economics.
