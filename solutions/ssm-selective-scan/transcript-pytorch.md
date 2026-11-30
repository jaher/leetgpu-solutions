# Transcript — ssm-selective-scan (PyTorch, GB10)

**Problem (#94, medium):** selective scan, same contract.

## Design

Sequential over T with batched (D, N) state updates per (b, t):

```python
abar = torch.exp(delta[b, t].view(D, 1) * A)     # (D, N)
bbar = delta[b, t].view(D, 1) * B[b, t][None, :] * u[b, t].view(D, 1)
h = abar * h + bbar
y[b, t] = (C[b, t][None, :] * h).sum(dim=1)
```

in fp64, plus the vectorized `skip * u` term at the end. The
recurrence is inherently serial over T; each step is one fused
(D, N) multiply-add. First try — no bugs (the #110 GAE lessons —
separate delta vs gamma constants, division-free scan — applied
directly; here the constant IS delta everywhere so no conflation
hazard).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh ssm-selective-scan --skip-cuda
PASS ssm-selective-scan (triton:PASS pytorch:PASS mojo:PASS )
```
