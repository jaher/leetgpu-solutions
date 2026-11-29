# simple-inference — Modular Mojo transcript

## Goal

LeetGPU #41 (easy), phase 2, Mojo path: a Linear layer on the GB10 via a
Mojo GPU kernel (Mojo 1.2.0, max.gpu API). The upstream spec passes an
nn.Module — not expressible in Mojo — so the Mojo solution implements
the same computation from raw weight/bias pointers (flattened
parameters fed directly).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

The matrix-multiplication 4×4 register-tile kernel adapted to transposed
weights: `out[bt, of] = sum_i x[bt, i] * w[of, i] + b[of]` — the W rows
are contiguous along the contraction axis, so the 4-wide tile reads 4
consecutive W values per k (stream-friendly), and the bias adds once at
the end. Bounds-guarded edge path for arbitrary batch/in/out.

## Development

One expectation bug — mine, not the kernel's: I hand-computed the
statement example as [3.6, 2.2] (reading W column-major), but nn.Linear
computes `x @ W.T + b`, giving [2.6, 2.7]. Verified against torch, fixed
the expectation; the kernel was correct (worst 0.0 both cases after).

## Verification

`python3 harness/test_phase2.py mojo simple-inference` → PASS (2 cases:
the statement's fixed-weight example (exact vs the torch-verified 2.6/2.7)
and a 128×64→32 random case vs host reference, worst 0.0).

## Benchmarks (GB10, sm_121; batch 1000, 512→256, 50-run mean, host clock)

| variant | time | throughput |
|---|---|---|
| F.linear (cuBLAS) | 0.0329 ms | 7.96 TFLOPS |
| triton 64×128×32 ieee | 0.0515 ms | 5.09 TFLOPS |
| mojo 4×4 regtile | 2.52 ms | 0.10 TFLOPS |
| CUDA scalar GEMV-style (phase-1) | — | launch-bound (~10 µs measured via harness) |

The Mojo pointer-kernel path is 75× off cuBLAS here: without smem
staging each k step re-streams 4 W-rows per thread from L2 (the matmul
case amortized this with K-tiles; Linear's W.T layout defeats the 4×4
A/B reuse pattern). Recorded as the structural limit of this kernel
style; the CUDA phase-1 variant with smem staging is the fast custom
path at this shape.

## Teaching pass

- nn.Linear is `x @ W.T + b`: W is (out, in) row-major, so each output
  feature reads a CONTIGUOUS W row — the opposite of the matmul kernel's
  B-column reads. Same 4×4 tile structure, different data flow.
- Expectation-first verification caught my own W-orientation error
  before it could become a "kernel bug" hunt — always compute the
  expected values with the reference library, not by hand.
- When the kernel style can't express smem staging, register tiling
  alone plateaus hard on weight-stationary GEMMs (0.10 vs 5-8 TFLOPS) —
  a structural note for the remaining phase-2 GEMM-family Mojo ports.
