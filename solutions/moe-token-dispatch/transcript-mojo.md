# Transcript — moe-token-dispatch (Mojo 1.2.0, max.gpu, GB10)

**Problem (#91, medium):** same contract. One thread per expert
(grid_dim=E, block_dim=1): serial walk over all T tokens in index
order with a running rank counter; matching tokens copy their
D-wide row to `dx[(e*cap + rank)*D]`. Count = final counter, written
once per expert. The single-thread walk IS the stable order — T×E
total steps (~130k at the perf shape) is trivially cheap and needs
no atomics, no scans, no flags.

The dispatched buffer is zero-filled host-side before the launch
(positions beyond counts are unconstrained by the statement, but
the CUDA reference compares the FULL buffer against its zero-filled
own).

## Bugs hit

1. **Int32/Int casts** — `href_tc[k] = slot` (Int slot into an
   Int32 buffer) and `hdx[i] - Float64(...)` (Float32 buffer value
   vs Float64 reference needed an explicit widening). The usual
   Mojo dtype discipline.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/moe-token-dispatch/moe_token_dispatch.mojo
case T= 4  D= 2  E= 2  cap= 4  ok (bad  0 )
case T= 8  D= 4  E= 3  cap= 8  ok (bad  0 )
case T= 100  D= 8  E= 4  cap= 100  ok (bad  0 )
case T= 2048  D= 32  E= 8  cap= 2048  ok (bad  0 )
moe-token-dispatch mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh moe-token-dispatch --skip-cuda
PASS moe-token-dispatch (triton:PASS pytorch:PASS mojo:PASS )
```
