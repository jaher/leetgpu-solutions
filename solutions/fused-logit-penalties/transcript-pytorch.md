# PyTorch Transcript — Fused Logit Penalties (LeetGPU #121)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same semantics.

## Design

Per-request list pass building seen (bool) and cnt (scatter_add over
filtered non-padding tokens), then the penalty chain fully vectorized
over (B, V) in fp64: mult = where(z > 0, 1/r, r); z = where(seen,
z·mult, z); z −= freq·cnt; z = where(cnt > 0, z − pres, z). The
divide-positives/multiply-non-positives asymmetry collapses into one
multiplication by the reciprocal choice — matches the reference's
branch form exactly.

## Development

### Attempt 1: passed first try

All 6 spec cases pass; the statement example matches the doc values
cell-for-cell.

## Result

PASS all 6 shapes. Files: solutions/fused-logit-penalties/pytorch.py.
Verified with harness/test_phase2.py pytorch fused-logit-penalties.
