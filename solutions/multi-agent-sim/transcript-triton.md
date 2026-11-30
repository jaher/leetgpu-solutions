# Transcript — multi-agent-sim (Triton, GB10 / sm_121)

**Problem (#14, hard):** `agents` is 4N floats; agent i is
`[x, y, vx, vy]` at indices `[4i, 4i+1, 4i+2, 4i+3]`. For each agent,
neighbors are `j != i` with `dist(i, j) < 5.0` (STRICT). Compute the
mean neighbor velocity `v_avg` (own velocity if no neighbors), then
`v_new = v + 0.05*(v_avg - v)`, `p_new = p + v_new`, and write
`agents_next[i] = [p_new, v_new]`. fp32 I/O; tolerance
`atol=rtol=1e-4`.

## Design

O(N²) neighbor search with **one program per agent i** (the N-body
#101 pattern): scalar accumulators `sx/sy/cnt` over a scalar loop
`for j in range(0, N)`, radius test `dx*dx + dy*dy < 25.0` in fp64.
The self is excluded by the explicit `dx == 0.0 and dy == 0.0` test —
an agent at distance 0 from itself must not be a neighbor, and the
`<` strictness makes the r = 5.0 boundary case non-neighbor (the
statement example: agents at (0,0) and (3,4) — exactly 5.0 apart —
both keep their own velocity).

Divergence on the radius test costs nothing here: the accumulators
are scalars, so there is no tile-level masking machinery, and a
tile-matrix design would re-load positions N times anyway.

## Spec harness (`harness/specs2/multi-agent-sim.py`)

fp64 `_reference` mirrors the CUDA fp32 reference exactly (per-agent
loop, strict `< 5.0`, `cnt == 0` fallback to own velocity, update
order velocity-then-position). Output prefilled with 777.0. Cases:
the statement example (boundary), an in-radius pair, N=1, a dense
cluster at origin (N=64), mixed cluster+far (N=128), N=1000 and
N=4096 uniform (`ud(-20,20)` / `vd(-2,2)`, seed 14 — perf case
reduced from 10000).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-agent-sim --skip-cuda
PASS multi-agent-sim (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs. Applied lessons: fp64 accumulators; strict `<`;
explicit self-exclusion; `cnt` promoted to float for the division.
