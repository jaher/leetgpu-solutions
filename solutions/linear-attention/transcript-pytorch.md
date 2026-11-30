# Transcript — linear-attention (PyTorch, GB10)

**Problem (#56, hard):** linear attention with the ELU+1 feature
map, same contract.

## Design

Four fp64 tensor ops — the associativity trick directly:

```python
KV  = Kp.t() @ Vd        # (d, d)
ksum = Kp.sum(dim=0)     # (d,)
num  = Qp @ KV           # (M, d)
den  = Qp @ ksum         # (M,)
output = num / den[:, None]
```

with `phi = where(x > 0, x + 1, exp(x))` applied to Q and K in fp64
(the exp branch overflows nothing — exp(-100) underflows to 0,
which is the correct ELU+1 limit). Downcast once at the end.

First try — no bugs. M=2048 d=128 runs as three batched matmuls.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh linear-attention --skip-cuda
PASS linear-attention (triton:PASS pytorch:PASS mojo:PASS )
```
