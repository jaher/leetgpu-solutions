# fp16-batched-matmul — Modular Mojo transcript

## Goal

LeetGPU #57 (medium), phase 2, Mojo path: batched fp16 GEMM on the GB10
via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

The fp16 GEMM 4×4 register-tile kernel with the batch folded into
block_idx.y above the m-tiles (`bid_y // m_tiles` = batch). Float16
pointers, explicit Float32 casts, edge-tile fallback.

## Development

One naming fix (`b` was the kernel parameter for the B matrix — the
batch variable needed `bmat`/`b` separation). One expectation bug —
MY hand arithmetic AGAIN (batch-1 values [84,78,104,96] instead of the
torch-verified [92,68,128,95]): the kernel was correct on the first
run; the torch-verify-first rule (now three-time-learned) produced the
fix.

## Verification

`python3 harness/test_phase2.py mojo fp16-batched-matmul` → PASS (2
cases: the statement's 2-batch example (torch-verified values) and a
3×63×65×33 random case — 0 tolerance violations).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.023 ms, 46.3 TFLOPS at the perf shape).

## Teaching pass

- Batch decoding in the block-index math (bid_y // m_tiles) keeps the
  kernel identical to the flat GEMM — only the base offsets change.
- Kernel parameter names shadow at the SAME scope as locals in Mojo 1.2
  (invalid redefinition) — pick distinct names upfront (bmat vs b).
- Third hand-computed expectation failure: torch-verify-first is now a
  hard rule for ANY multi-term expected value.
