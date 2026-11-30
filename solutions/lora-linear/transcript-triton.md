# Triton Transcript — LoRA Linear (LeetGPU #85, medium)

## Goal

Phase-2 Triton port of the LoRA forward pass: out = x·Wᵀ +
s·(x·Aᵀ)·Bᵀ, weights (out, in) row-major, fp32, tol atol=rtol=1e-3
(fp64 reference). Perf batch=256, d_in=d_out=4096, rank=64.

## Design

Two kernels exploiting the rank structure (rank ≤ 256 ≪ d_in):

1. `_lora_hidden_kernel`: hidden = x·Aᵀ, shape (batch, rank) — a
   low-rank GEMM, tile (BM×BR) with BK over d_in, ieee dot.
2. `_lora_out_kernel`: one program per (batch-tile, dout-tile); the
   base term streams K over d_in with ieee dots (W loaded as
   W[n, k] → trans for Wᵀ), then the lora term runs a rank-length
   BK loop over hidden·Bᵀ in the same program; store
   acc + scale·lacc.

Keeping the lora term inside the output kernel avoids materializing
scale·hidden or a third launch; hidden (batch, rank) is small
(256×64 = 16K floats at perf size).

## Development

### Attempt 1: passed first try

All 6 spec cases (rank=1 minimal, tiny, odd, moderate, perf-lite
256×1024×1024 r=64) passed immediately. The transposed-weight GEMM
pattern (load W[n,k] and tl.trans) is established from
matrix-multiplication (#6) and swiglu (#84).

## Result

PASS all 6 shapes. Files: solutions/lora-linear/triton.py. Verified
with harness/test_phase2.py triton lora-linear and
tests/run_exercise.sh lora-linear.
