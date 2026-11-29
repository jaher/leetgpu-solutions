# swiglu — Modular Mojo transcript

## Goal

LeetGPU #54 (easy), phase 2, Mojo path: `out[i] = silu(x1[i]) * x2[i]`
on the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-output; loads from `tid` and `tid + half`, silu via
std.math exp, two multiplies. Block 256. Fully established pattern
(silu + a second operand read).

## Development

First try passed (worst 6e-8 / 6e-7 scaled — the fp64-host-reference +
1e-4-scaled-gate convention from gelu/silu held with no new issues).

## Verification

`python3 harness/test_phase2.py mojo swiglu` → PASS (2 cases: the
statement's [1,2,3,4] example and a 1,000,003-half random payload —
both host-referenced).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton number
above (227 GB/s fused, 3.2× the eager path).

## Teaching pass

- Gated activations in Mojo are just two pointer reads + the activation
  math — no structural difference from single-input elementwise ops.
- The established Mojo phase-2 template (LCG payload → device buffers →
  enqueue → host compare) now solves an elementwise problem in one pass
  with zero language surprises.
