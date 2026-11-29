# rope-embedding — Modular Mojo transcript

## Goal

LeetGPU #61 (medium), phase 2, Mojo path: rotate-half RoPE on the GB10
via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One thread per (row, half-column): loads x1/x2/c1/c2/s1/s2 (H apart),
stores both halves. 5 streams over 2 outputs. Block 256 over M·H threads.

## Development

One expectation bug — mine again, not the kernel's: hand-computed the
fixed case as [1, −2, 1, 3] but the correct values (verified against
torch AFTER the failure) are [1, −3, 2, 3] — I'd mixed up which x2
element pairs with which column. The simple-inference lesson ("compute
expected values with the reference library, not by hand") applied
retroactively; the kernel was correct on the first run.

## Verification

`python3 harness/test_phase2.py mojo rope-embedding` → PASS (2 cases:
the fixed 4-wide example (torch-verified [1, −3, 2, 3]) and a 517×128
random case vs host fp64 reference at 6e-8 scaled).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (9.48 ms at 1M×128, 226 GB/s).

## Teaching pass

- Same dual-half structure as the Triton kernel: one thread computes
  both halves from one load set — the RoPE pairing (x1 at col, x2 at
  col+H) is the whole indexing problem.
- Hand-computed RoPE expectations failed TWICE now (simple-inference's
  W.T, this column pairing) — the torch-verify-first rule is now
  mandatory for any multi-index formula.
