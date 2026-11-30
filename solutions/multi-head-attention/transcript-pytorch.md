# PyTorch Transcript — Multi-Head Attention (LeetGPU #12, hard)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): per-head slices + softmax
+ matmul.

## Design

h loop over contiguous column slices: Qh/Kh/Vh = X[:, off:off+dk]
(contiguous views — no transposes), P = softmax(Qh @ Kh.t() * scale),
res slice write. fp64 intermediates (the harness reference is fp64;
fp32 softmax·V at N=1024 would drift past the 1e-3 bar). Output
copy_.

## Development

### Attempt 1: passed first try

All 8 spec cases pass. The head partition is column-contiguous by
construction (Q_i = columns [i·dk, (i+1)·dk)) — no reshape/transpose
ambiguity to get wrong, unlike BHTD/BTHD layouts.

## Result

PASS all 8 shapes. Files: solutions/multi-head-attention/pytorch.py.
Verified with harness/test_phase2.py pytorch multi-head-attention.
