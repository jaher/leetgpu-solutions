# Transcript — gpt2-block (PyTorch, GB10)

**Problem (#74, hard):** pre-norm GPT-2 block, same contract.

## Design

The reference pipeline in fp64 tensor ops: `_ln` (mean/var/rstd
rowwise), `_mm` (weight-buffer slice → view(K,N) → matmul + bias),
per-head column slices of the (T, 2304) QKV with
`softmax(Q@K.t()*0.125) @ V`, `_gelu` (tanh form), two residuals.
Downcast once at the end.

One bug: a missing `W_B2` constant (NameError) — the offset table
has 12 entries and I'd defined 11. Fixed and passed.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh gpt2-block --skip-cuda
PASS gpt2-block (triton:PASS pytorch:PASS mojo:PASS )
```
