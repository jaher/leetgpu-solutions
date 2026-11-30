# Transcript — llama-transformer-block (PyTorch, GB10)

**Problem (#93, hard):** pre-norm Llama block, same contract.

## Design

The reference pipeline in fp64: `rmsnorm` (mean of squares, no mean
subtraction, no bias), `mmtb` (`inmat @ W.view(N,K).t()` — the
(out,in) row-major convention means transpose), RoPE per head
(pairs (c, c+32) within each 64-wide head), causal GQA with
`hkv = hq // 4` and a shared tril mask, SwiGLU
`gate / (1 + exp(-gate)) * up`, two residuals. Downcast once.

Draft-review catch: the first draft applied RoPE to K twice (once
via a stray `rope(...)` on a re-computed k). Fixed before running —
K is roped exactly once, after the W_K projection.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh llama-transformer-block --skip-cuda
PASS llama-transformer-block (triton:PASS pytorch:PASS mojo:PASS )
```
