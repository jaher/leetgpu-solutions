# gemm — Modular Mojo transcript

## Goal

LeetGPU #22 (medium), phase 2, Mojo path: fp16 GEMM with fp32
accumulate on the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

4×4 register tile (16 fp32 accumulators) over Float16 device buffers:
loads convert fp16→fp32 per element, the k-loop accumulates in fp32,
the epilogue reads C (fp16→fp32), applies alpha/beta, rounds to fp16
on store. Scalar kernel args (Float32 alpha/beta). Edge-tile fallback
for arbitrary M/N/K.

## Development

First try passed (Float16 pointers + explicit Float32(...) casts at
every arithmetic site; Float16(...) on store). The gate on the random
case uses the upstream 0.05 relative tolerance — fp16 inputs (10-bit
mantissas) vs the fp64 reference of the SAME rounded inputs leaves
~5e-3 relative from output rounding, well inside.

## Verification

`python3 harness/test_phase2.py mojo gemm` → PASS (2 cases: the 2×2×2
fixed example → [[20,23],[44,51]] exact; 256×192×128 random with 0
tolerance violations).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the scalar-CUDA-core structure's pace
sits far below the Triton tensor-core number (59.6 TFLOPS) — recorded
as the pointer-kernel style's fp16 ceiling (no WMMA exposure in this
driver path).

## Teaching pass

- Float16 device buffers work end-to-end in the pointer-kernel style;
  every arithmetic op needs explicit Float32(...) casts (fp16 has no
  mixed-precision operators in Mojo 1.2).
- fp32 accumulators with fp16 in/out is exactly the tensor-core data
  flow — expressible scalar-ly, just not at tensor-core speed without
  WMMA (not exposed in this driver path).
