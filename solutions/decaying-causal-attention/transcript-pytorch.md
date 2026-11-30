# Transcript — decaying-causal-attention (PyTorch, GB10)

**Problem (#92, medium):** decaying causal attention, same contract.

## Design

Four fp64 ops: build the (N, N) decay matrix once
(`where(diff >= 0, pow(gamma, diff), 0)` on the index-difference
grid), score `Q @ K.t() * scale`, mask-multiply, `@ V`. γ=1 makes
pow return exact 1s (pure causal sum); γ<1 underflows gracefully to
0 for large age gaps (exp semantics — matches the reference).

First try — no bugs.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh decaying-causal-attention --skip-cuda
PASS decaying-causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```
