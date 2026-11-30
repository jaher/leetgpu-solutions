# Transcript — linear-attention (Mojo 1.2.0, max.gpu, GB10)

**Problem (#56, hard):** linear attention, same contract. Three
kernels, atomic-free: phi elementwise (ternary scalar form — Mojo
1.2 has no branchless where for scalars, `x + 1.0 if x > 0.0 else
exp(x)` parses fine); kv_ks one thread per column (fp64 ksum then
fp64 KV column folds); out one thread per query row (fp64 den then
per-column num/divide). Host reference: the same fp64 math
serially.

## Bugs hit

None in the final form — the first draft had a placeholder device
path (V never copied to the device, a debug print instead of the
output compare) that was completed before the first run.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/linear-attention/linear_attention.mojo
case M= 2  d= 4  kind= 0  ok (bad  0 )
case M= 1  d= 8  kind= 1  ok (bad  0 )
case M= 32  d= 16  kind= 2  ok (bad  0 )
case M= 64  d= 32  kind= 1  ok (bad  0 )
case M= 8  d= 7  kind= 3  ok (bad  0 )
case M= 32  d= 128  kind= 1  ok (bad  0 )
linear-attention mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh linear-attention --skip-cuda
PASS linear-attention (triton:PASS pytorch:PASS mojo:PASS )
```
