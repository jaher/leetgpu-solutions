# Transcript — multi-agent-sim (PyTorch, GB10)

**Problem (#14, hard):** boids flocking step — neighbors
`j != i` with `dist < 5.0` strict; `v_avg` = mean neighbor velocity
(own velocity if none); `v_new = v + 0.05*(v_avg - v)`;
`p_new = p + v_new`. fp32 I/O, tol 1e-4/1e-4.

## Design

One vectorized O(N²) pass in fp64:
- `dx, dy` as (N, N) outer differences; `d2 = dx² + dy²`.
- `nb = d2 < 25.0` with the diagonal removed via
  `nb.fill_diagonal_(False)` — self-exclusion without a loop.
- `vsum = nb.double() @ a[:, 2:4]` — the neighbor-mask row dot the
  velocity matrix is exactly the sum of neighbor velocities.
- `vavg = where(cnt > 0, vsum / cnt.clamp(min=1), own_v)` — rows with
  no neighbors keep their own velocity; `clamp(min=1)` avoids 0/0.
- Update, `cat([pnew, vnew])`, downcast once to fp32 into
  `agents_next`.

The mask-matmul trick replaces a scatter; no atomics, one fused op.
fp64 throughout (matching the fp64 host reference), downcast only at
the end.

## Spec harness

Same spec as Triton (7 cases, 777-prefilled outputs, boundary r=5.0
case included).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-agent-sim --skip-cuda
PASS multi-agent-sim (triton:PASS pytorch:PASS mojo:PASS )
```

First try — no bugs. Note `fill_diagonal_` mutates in place, so `nb`
is built as a fresh comparison result, not a view of `d2 < 25.0`
aliased elsewhere.
