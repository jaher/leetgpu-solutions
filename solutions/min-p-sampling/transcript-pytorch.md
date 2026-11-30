# PyTorch Transcript — Min-P Sampling (LeetGPU #104, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): stable softmax, min-p mask
in the e domain, renormalize.

## Design

Four ops: m = logits.max(dim=1, keepdim=True).values; e = exp(logits −
m); e = where(e < min_p, 0, e); probs.copy_(e / e.sum(dim=1,
keepdim=True)). The where-form is safe here (full-tensor op, no
masked-lane issue). Rows sum to exactly 1 (e/e.sum), masked exactly 0.

## Development

### Attempt 1: passed first try

All 11 spec cases pass — including the statement example ([0, 0.09,
0.2447, 0.6652] rows). One spec authoring bug fixed en route: the
case-3 handmade logits (all-integer Python list) built as int64 —
torch.tensor dtype inference — silently breaking the Triton path
(fixed with .float(); documented in the Triton transcript).

## Result

PASS all 11 shapes. Files: solutions/min-p-sampling/pytorch.py.
Verified with harness/test_phase2.py pytorch min-p-sampling.
