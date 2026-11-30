# PyTorch Transcript — SwiGLU MLP Block (LeetGPU #84, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): gate = x@W_gate,
up = x@W_up, h = SiLU(gate)·up, output = h@W_down. fp32.

## Design

Four tensor ops: two matmuls, SiLU as gate/(1+exp(-gate)) (division
form — sigmoid(z) then z*sigmoid(z) is equivalent; the division form
matches the reference exactly), elementwise multiply, final matmul,
output.copy_(). fp32 matmul default is 'highest' in torch 2.14 (no
tf32 concern, unlike conv).

## Development

### Attempt 1: passed first try

All 7 spec cases pass, including the statement's hand-checked 0.7311
diagonal example (cross-verified when the spec was written) and the
neg-gate case exercising SiLU's negative branch.

## Result

PASS all spec shapes. Files: solutions/swiglu-mlp-block/pytorch.py.
Verified with harness/test_phase2.py pytorch swiglu-mlp-block.
