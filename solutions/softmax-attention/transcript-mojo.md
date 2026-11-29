# softmax-attention — Modular Mojo transcript

## Goal

LeetGPU #6 (medium), phase 2, Mojo path: single-head fp32 attention on
the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-pass per-row: kernel 1 (rowmax) — one block per query row, lanes
stride the keys, per-lane max score into slots (host folds); kernel 2
(rowout) — one thread per (row, d-col), recomputes the scores (d MACs
each), accumulates exp(s−m) weights and the weighted V sum in one pass,
normalizes. O(M·N·d) score recompute — verification-grade; the flash
structure needs cross-lane state this driver path can't express.

## Development

Cleanups: Float64→Float32 conversions need explicit casts in the host
reference; the case-1 reference's scale handling was rewritten (the
first draft mixed scale applications). The kernel itself passed both
cases first try.

## Verification

`python3 harness/test_phase2.py mojo softmax-attention` → PASS (2
cases: the statement example (torch-verified [4.2888, 5.2888, 6.2888,
7.2888] — my hand estimate was wrong AGAIN, the fp64 host reference
and torch agree) at 4.8e-7; 16×8×8 random at 7.5e-9).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the two-pass structure is verification-
grade — the Triton flash number (0.048 ms) is the perf reference.

## Teaching pass

- Softmax attention without cross-lane reductions: rowmax via slots +
  host fold, then a per-(row, col) second pass that recomputes scores —
  the score dot product is cheap relative to the exp/PV work.
- The statement example hand-check failed a FOURTH time (softmax
  weights mis-added); the fp64 host reference + torch agree with the
  kernel — the torch-verify-first rule now covers attention numerics.
