# sigmoid — Modular Mojo transcript

## Goal

LeetGPU #68 (easy), phase 2, Mojo path: `Y = sigmoid(X)` on the GB10 via
a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-element: `1/(1+exp(-v))` with std.math exp. Block 256.
fp64 host reference with a tight 1e-6 absolute gate (sigmoid outputs are
bounded [0,1] — absolute error is the honest metric).

## Development

First try passed (worst 6e-8 — fp32 exp matches fp64 to well under the
gate; the ±1000 overflow tails exact via IEEE).

## Verification

`python3 harness/test_phase2.py mojo sigmoid` → PASS (2 cases: fixed
values incl. ±1000 tails, 1,000,003 random — both worst 5.96e-8).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton/library
numbers above (229–231 GB/s at 50M, DRAM peak).

## Teaching pass

- Bounded-output activations (sigmoid ∈ [0,1]) make absolute-error
  gates meaningful — 1e-6 absolute is ~fp32 epsilon at unit scale.
- IEEE overflow semantics = correct saturation for free; no branchy
  clamping in any of the three languages.
