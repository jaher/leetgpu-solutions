# Transcript — moe-token-dispatch (Triton, GB10 / sm_121)

**Problem (#91, medium):** scatter tokens (T, D) into per-expert
buffers dispatched_x (E, capacity, D) grouped by expert_idx,
ascending token order within each expert; token_counts(E). Values
copied at 1e-5; perf T=16384 D=512 E=8.

## Design

E-pass stable compaction — one kernel launch per expert e (E ≤ 64),
each a SINGLE program: chunked walk over all T tokens maintaining a
running scalar counter `rank`; the one-hot flag cumsum (exclusive)
gives each matching token's within-chunk rank, added to the carried
`rank` for the global slot; the D-wide row copies as a (CH, 256)
masked tile load/store with `flag == 1` as the row mask. Count for
expert e is the final counter — written once by the program (no
atomics anywhere; a single program per expert IS index order — the
sorting #15 contiguous-owner lesson at its simplest).

Destinations: `dx[e * cap * D + dest * D + d]` — the flat
per-expert layout with the expert base folded into the store offset.

## Spec harness (`harness/specs2/moe-token-dispatch.py`)

fp64 reference (per-expert `nonzero` compaction — ascending by
construction), 4 cases mirroring the CUDA spec's (T, D, E, cap,
seed) tuples, with the perf shape reduced to T=2048 D=512. check()
compares counts exactly and only the first token_counts[e] rows per
expert (positions beyond counts are unconstrained).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh moe-token-dispatch --skip-cuda
PASS moe-token-dispatch (triton:PASS pytorch:PASS mojo:PASS )
```
