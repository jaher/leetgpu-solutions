# Transcript — causal-attention (PyTorch, GB10)

**Problem (#53, hard):** single-head causal SDPA, same contract.

## Design

Full (M, M) fp64 score matrix, `masked_fill(~tril, -inf)`,
`torch.softmax(dim=-1)`, `@ V` — five ops, no loop. Downcast once
into the output buffer. The masked rows produce exact 0
probabilities from softmax(-inf) (torch handles all-inf rows as
NaN, but causal rows ALWAYS include the diagonal j = i, so no
row is fully masked — no NaN hazard).

First try — no bugs. The fp64 matmul chain matches the reference
arithmetic; M=1024 d=128 runs in one shot.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh causal-attention --skip-cuda
PASS causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```
