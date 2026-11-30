# Adder Transformer Inference — PyTorch transcript (LeetGPU #76)

**Spec**: batched autoregressive decode, 2-wide hidden state, 10-param
transformer; tolerance 2e-3; perf batch=100000.

## Implementation

The serial position loop (42 iterations, autoregressive) stays; the
BATCH axis is fully vectorized fp64 tensor ops: per position, the
embedding/RMS/projection math is (B,)-shaped, the attention is a
(B, pos+1) masked softmax over the KV cache tensor, and the decode-step
logits are a (B, 10) tied-embedding product with argmax. fp64
throughout; `copy_` to the fp32 output.

Bugs fixed in-session: h sized (B, 31) instead of (B, 42) (IndexError
writing decode states), and scalar `torch.cos(pos*om)` calls that
needed `math.cos` (python-float rotation constants).

All 3 spec cases pass (statement example batch=2, single batch=1,
random batch=100).

## Result

```
== adder-transformer: pytorch PASS     (all 3 spec cases)
PASS adder-transformer (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh adder-transformer`.
