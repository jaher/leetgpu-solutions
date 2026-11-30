# Transcript — multi-agent-sim (Mojo 1.2.0, max.gpu, GB10)

**Problem (#14, hard):** boids flocking step, same contract as the
Triton/PyTorch versions: strict `< 5.0` neighbors, own-velocity
fallback, `v_new = v + 0.05*(v_avg - v)`, `p_new = p + v_new`.

## Design

One THREAD per agent i (grid `(N+255)//256 × 256`), fp64 fold over
all N agents — the N-body #101 pattern. Bounds guard `i < N` on the
grid-oversubscribed launch. Self-exclusion via the explicit
`dx == 0.0 and dy == 0.0` test; strict `<` keeps the r = 5.0 boundary
out. No atomics (one owner per output element).

Host side: same LCG fill pattern as every prior problem; the fp64
host reference runs the identical fold serially. Cases: statement
example (kind 0), N=1, dense cluster (kind 2, positions scaled to
±0.5), cluster+far (kind 3, second half displaced by +50), N=1000
uniform. Tolerance 1e-4/1e-4, bad≤3 diagnostics.

## Bugs hit

1. **`out` reserved** (6th occurrence of this lesson): the kernel
   parameter `out` fails to parse (`expected argument name`). Renamed
   to `onx`. This keeps biting — the memory note now says every
   Mojo kernel output param must avoid `out`/`ref` up front.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/multi-agent-sim/multi_agent_sim.mojo
case N= 2  kind= 0  ok (bad  0 )
case N= 1  kind= 1  ok (bad  0 )
case N= 64  kind= 2  ok (bad  0 )
case N= 128  kind= 3  ok (bad  0 )
case N= 1000  kind= 1  ok (bad  0 )
multi-agent-sim mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-agent-sim --skip-cuda
PASS multi-agent-sim (triton:PASS pytorch:PASS mojo:PASS )
```
