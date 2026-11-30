# Triton Transcript — SwiGLU MLP Block (LeetGPU #84, medium)

## Goal

Phase-2 Triton port of the LLaMA-style FFN: output = (SiLU(x·W_gate) ⊙
(x·W_up))·W_down, weights (in, out) row-major, fp32. Tolerances mirror
the CUDA harness: 2e-3+2e-3 vs fp64 for K ≤ 512 cases; the perf-size
chain (K in the thousands, outputs O(10³)) is checked in the spec at
the fp32 noise floor (atol=2e-2) — the platform never checks that
regime against fp64 (its own perf case compares fp32-vs-fp32 with
shared accumulation order at 1e-3).

## Design

Two kernels (the fused dual-GEMM saves one full read of x):

1. `_swiglu_stage1`: one program per (BM×BF) tile of the (M, F) hidden;
   ONE K-loop over D loads the x tile once and feeds two ieee dots
   (gate and up accumulators); SiLU(gate)·up applied in registers,
   h (M, F) stored fp32. SiLU(z) = z/(1+exp(-z)).
2. `_gemm_kernel`: plain h·W_down GEMM (BM×BD tiles, BK over F).

BM=16/BF=32/BK=64, 4 warps. input_precision="ieee" on all dots — the
tf32 default is marginal at the 2e-3 bar on K=256..512 cases (the
matrix-multiplication #6 lesson; ieee costs nothing at these sizes).

## Development

### Attempt 1: passed first try

All 7 spec cases (statement example, 1×1×1, odd dims, neg-gate SiLU
branch, moderate, perf-lite 512×2048×4096) passed immediately. The
dual-accumulator K-loop is the same shape as attn-w-linear-bias (#55)'s
Q/K dots.

## Result

PASS all spec shapes. Files: solutions/swiglu-mlp-block/triton.py.
Verified with harness/test_phase2.py triton swiglu-mlp-block and
tests/run_exercise.sh swiglu-mlp-block.
