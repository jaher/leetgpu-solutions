# PyTorch Transcript — Beam Search Step (LeetGPU #98, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): per batch, top-K by
descending score over the K×V candidate matrix, with parent/token
decomposition of the flat index.

## Design

Three ops: cand = (beam_scores.unsqueeze(-1) + token_logprobs).view(B,
K*V); torch.sort(cand, dim=1, descending=True, stable=True); slice :K
and decompose idx//V, idx%V. stable=True per the moe-topk-gating
lesson (torch.topk's CUDA tie order is unstable; sort-stable is
deterministic — moot here with distinct scores, but the convention
costs nothing). Outputs via copy_ with explicit int32 casts.

## Development

### Attempt 1: passed first try

All 8 spec cases pass; the statement example verified by hand when the
spec was written ([-0.8, -1.1], parents [0, 1], tokens [0, 1]).

## Result

PASS all 8 shapes. Files: solutions/beam-search-step/pytorch.py.
Verified with harness/test_phase2.py pytorch beam-search-step.
