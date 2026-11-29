# batched-matrix-multiplication — Modular Mojo transcript

## Goal

LeetGPU #30 (medium), phase 2, Mojo path: batched fp32 GEMM on the GB10
via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

The fp16 bmm kernel (#57) with Float32 pointers — no casts needed,
fp32 accumulators throughout. Batch folded into block_idx.y above the
m-tiles; scalar edge path.

## Development

First try passed (the expected values for case 0 came from the
torch-verified #57 run — no hand arithmetic this time).

## Verification

`python3 harness/test_phase2.py mojo batched-matrix-multiplication` →
PASS (2 cases: the statement's 2-batch example (torch-verified values
reused from #57) exact; 3×63×65×33 random vs host fp64 at 1e-4 scaled
— 0 mismatches).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.090 ms at the perf shape).

## Teaching pass

- fp32 batched GEMM in the pointer-kernel style = the fp16 version
  minus every cast — the simplest GEMM port of the set.
- Reusing torch-verified expected values across sibling problems
  (#57 → #30's statement example is the same A/B) eliminates the
  hand-arithmetic failure class entirely.
