# Transcript — decaying-causal-attention (Mojo 1.2.0, max.gpu, GB10)

**Problem (#92, medium):** same contract. One THREAD per query row:
per output element, a single fp64 weighted fold over m ≤ n —
`score(m) * gamma^(n-m) * V[m][e]` with the decay as
`exp(age * log(gamma))` (fp64, pow-free). No softmax passes at all
— the #102 three-pass structure degenerates to one pass because
there's no normalization.

## Bugs hit

1. **`neg * r` type mismatch** — the sign multiplier for the
   all-negative case was a Float64 literal against Float32 rng
   values; typed `var neg: Float32`.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/decaying-causal-attention/decaying_causal_attention.mojo
case N= 1  D= 4  g= 0.9  kind= 0  ok (bad  0 )
case N= 4  D= 8  g= 1.0  kind= 0  ok (bad  0 )
case N= 4  D= 8  g= 0.1  kind= 0  ok (bad  0 )
case N= 8  D= 16  g= 0.9  kind= 1  ok (bad  0 )
case N= 16  D= 16  g= 0.8  kind= 2  ok (bad  0 )
case N= 30  D= 32  g= 0.95  kind= 0  ok (bad  0 )
case N= 100  D= 64  g= 0.9  kind= 0  ok (bad  0 )
decaying-causal-attention mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh decaying-causal-attention --skip-cuda
PASS decaying-causal-attention (triton:PASS pytorch:PASS mojo:PASS )
```
