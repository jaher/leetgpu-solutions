# PyTorch Transcript — LoRA Linear (LeetGPU #85, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): out = x@W.T +
lora_scale*(x@A.T)@B.T, fp32.

## Design

Three matmuls and an FMA: base = x @ w.t(); lora = (x @ a.t()) @ b.t();
output.copy_(base + lora_scale * lora). The (batch, rank) intermediate
never exceeds 256×256 — the low-rank path is negligible next to the
base GEMM. fp32 matmul default 'highest' in torch 2.14.

## Development

### Attempt 1: passed first try

All 6 spec cases pass, including the statement's hand-checked example
(1.5 diagonal, cross-verified when the spec was written). One spec bug
caught during authoring (not a solve bug): check() doubled x but not
w/a/b — double @ float raises in torch; all four operands need
.double().

## Result

PASS all 6 shapes. Files: solutions/lora-linear/pytorch.py. Verified
with harness/test_phase2.py pytorch lora-linear.
