# PyTorch Transcript — Softmax Attention Backward (LeetGPU #111)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): the backward chain in
tensor ops.

## Design

Six fp64 ops: P = softmax(QKᵀ·scale); dV = Pᵀ·dO; dP = dO·Vᵀ;
dS = (dP − rowsum(dP·P))·P·scale; dQ = dS·K; dK = dSᵀ·Q. fp64
intermediates (the harness reference is fp64; fp32 PᵀdO at M=512
would drift past 1e-4). The formula chain was cross-validated against
torch.autograd on a random (8, 12, 16) case at authoring time —
agreement to 1e-10 — and the statement's handmade example reproduces
the doc's dQ = [[−0.74, 0.10, 0.65, 0], [−0.55, 0, 0.55, 0]] exactly.

## Development

### Attempt 1: passed first try

All 9 spec cases pass. One spec-side fix: the handmade case tensors
(all-int Python lists) built as int64 — the #104 dtype trap — patched
with .float().

## Result

PASS all 9 shapes. Files:
solutions/softmax-attention-backward/pytorch.py. Verified with
harness/test_phase2.py pytorch softmax-attention-backward.
