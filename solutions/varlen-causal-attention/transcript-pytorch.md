# PyTorch Transcript — Variable-Length Causal Attention (LeetGPU #102)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): per sequence slice,
standard causal attention.

## Design

Host loop over S sequences (≤ 256): contiguous slice [st, en), scores
q@k.T/√d, tril mask via masked_fill(-inf), softmax, @v slice. The
packed layout makes every slice a contiguous view — no gather needed.
Output written per slice.

## Development

### Attempt 1: passed first try

All 10 spec cases pass; the statement example verified when the spec
was written (fp64 reference reproduces [1,2,3,4] / [3.4898,...] /
[9,10,11,12] exactly).

## Result

PASS all 10 shapes. Files:
solutions/varlen-causal-attention/pytorch.py. Verified with
harness/test_phase2.py pytorch varlen-causal-attention.
