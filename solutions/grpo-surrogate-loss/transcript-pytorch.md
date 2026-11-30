# PyTorch Transcript — GRPO Surrogate Loss (LeetGPU #109)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same scalar loss.

## Design

Group stats in fp64: mu = rewards.mean(dim=1, keepdim=True); sigma =
sqrt(mean((R−mu)²)) (POPULATION std — not the unbiased default);
A = (R−mu)/(sigma+1e-8) broadcast [:, :, None] over S. Token path:
r = exp(log_pi−log_pi_old), rc = clamp, L = minimum(r·A, rc·A),
K = exp(d)−d−1, output[0] = −(L − β·K).mean() — all fp64.

## Development

### Attempt 1: passed first try

All 7 spec cases pass; the statement example reproduces −0.17563.
The population-std convention (G divisor, not G−1) was read from the
CUDA reference before writing anything.

## Result

PASS all 7 shapes. Files: solutions/grpo-surrogate-loss/pytorch.py.
Verified with harness/test_phase2.py pytorch grpo-surrogate-loss.
