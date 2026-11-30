# Transcript — causal-attention (Mojo 1.2.0, max.gpu, GB10)

**Problem (#53, hard):** single-head causal SDPA, same contract.
One THREAD per query row (the #102 varlen pattern), three passes
over keys 0..m only — the causal bound IS the row index, so the
triangular load balance is inherent (row m does (m+1)·d score work).
fp64 accumulation, fp32 I/O. Host reference: same loop serially in
fp64.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/causal-attention/causal_attention.mojo
case M= 2  d= 4  kind= 0  ok (bad  0 )
case M= 1  d= 8  kind= 1  ok (bad  0 )
case M= 5  d= 16  kind= 1  ok (bad  0 )
case M= 16  d= 128  kind= 1  ok (bad  0 )
case M= 64  d= 64  kind= 1  ok (bad  0 )
causal-attention mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh causal-attention --skip-cuda
PASS causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs. The #102 three-pass template (denominator in
its own pass, scores recomputed per output element) and the #80
dsum-scope lesson transferred directly; nothing new hit.
