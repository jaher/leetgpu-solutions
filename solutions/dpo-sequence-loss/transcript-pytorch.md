# PyTorch Transcript — DPO Sequence Loss (LeetGPU #108)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same scalar loss with the
stable softplus.

## Design

Four fp64 ops: dpi/dref diffs, z = β·(dpi − dref), the stable split
torch.where(z >= 0, log1p(exp(−z)), −z + log1p(exp(z))), output[0] =
sp.mean(). torch's F.softplus is also stable, but the explicit split
mirrors the harness reference branch-for-branch (auditable at the
±500 extremes). fp64 accumulation per the harness's fp64 reference.

## Development

### Attempt 1: passed first try

All 7 spec cases pass; the statement example reproduces 0.67002.

## Result

PASS all 7 shapes. Files: solutions/dpo-sequence-loss/pytorch.py.
Verified with harness/test_phase2.py pytorch dpo-sequence-loss.
