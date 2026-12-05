# Transcript — GAE Reverse Scan (LeetGPU #110, medium)

## Goal

Generalized Advantage Estimation per batch row: with
`deltas[t] = rewards[t] + gamma·values[t+1] − values[t]` (values[S] = 0)
and `decay = gamma·lam`,

```
advantages[t] = deltas[t] + decay · advantages[t+1]
```

— a reverse linear recurrence with zero initial carry. rewards/values
(B,S) fp32, tol 1e-3. Perf shape: B=64, S=4096.

## Design

Chunk-parallel reverse scan in three kernels (block per batch row):

1. **fold**: thread c folds chunk [c·CS, (c+1)·CS) backward into a linear
   pair (A, B) where the chunk's first output is
   `adv[c0] = B_c + A_c · adv[c1]` — A = decay^(len), B = the backward
   fold of deltas with zero at the right edge.
2. **carry-compose**: thread 0 per row walks chunks RIGHT-TO-LEFT:
   `X[n−1] = 0`, `X[c] = B[c+1] + A[c+1]·X[c+1]` — X[c] is the advantage
   value entering chunk c from its right edge.
3. **apply**: thread c re-walks its chunk backward from `carry = X[c]`,
   writing every advantage.

The serial depth per thread drops from S to S/CS + S/CS (fold + apply)
with a trivially sequential compose of C ≤ 16 pairs.

## Development

1. First composition attempt composed the carries LEFT-to-RIGHT treating
   (A, B) as a forward linear map — **FAIL on S=257** (partial final
   chunk): `got -2.888, want 0.244`. Root cause: the carry flowing
   through a REVERSE recurrence is the advantage value at the chunk's
   RIGHT edge, so pairs compose from the last chunk backward with
   `X[c] = B[c+1] + A[c+1]·X[c+1]`. Rewrote the carry kernel with the
   correct direction → PASS all 14 cases (including S=257, decay=1, and
   the perf shape).

2. Benchmark (GB10, B=64 S=4096):

```
v1 thread-per-row serial     0.1250 ms
v2 chunked CS=256 (shipped)  0.0348 ms   <- winner
v3 chunked CS=128            0.0368 ms
v4 chunked CS=1024           0.0717 ms
v1 vs v2 max diff: 1.43e-06
```

- v2 is 3.6× faster than the serial thread-per-row walk (64 threads →
  64×16 threads doing 256-step walks).
- CS=256 is the sweet spot: CS=128 adds compose overhead, CS=1024
  re-serializes too much.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh gae-reverse-scan
== gae-reverse-scan
PASS
$ ./harness/multiarch.sh gae-reverse-scan
== gae-reverse-scan: sm_90 OK
== gae-reverse-scan: sm_100 OK
```

Harness cases mirror the upstream list: single step, gamma=0 (no
bootstrap or carry), lam=0 (pure one-step TD error), decay=1, all-zero
inputs, non-pow2 S=30, partial-final-chunk S=257, S=1024, and the perf
shape (64, 4096).

## Teaching pass

- **GAE is a reverse linear recurrence with unit affine**: identical
  structure to the linear-recurrence problem, run along −t. Chunk-parallel
  evaluation via (A, B) pairs works in either direction — but the
  composition ORDER must follow the data flow: reverse recurrences
  compose their chunk maps right-to-left.
- **Carry semantics for reverse scans**: the "carry into a chunk" is the
  recurrence value just past the chunk's right edge (advantages[c1]),
  not a left-edge quantity — getting this backwards passes small tests
  with a single chunk and only fails when a partial final chunk exists
  (S=257 here — the upstream test comment says exactly this).
- **Fold + apply re-reads the inputs**: both passes walk the chunk and
  recompute deltas; for this arithmetic density (3 flops per element)
  recompute is cheaper than staging deltas.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Reverse recurrence with chunk-parallel carry composition (X[c] = B[c+1] + A[c+1]·X[c+1]):
  the per-chunk sequential dependency is the structure; loads inside a chunk are dependent
  (each step needs the previous X). int4 would only help the elementwise (A,B) pre-reads —
  measured bandwidth at these sizes is already DRAM-class.
- **Checklist**: vectorized I/O — rejected (recurrence dependency) ✓; chunk-parallel scan ✓.

## Efficiency sweep round 6/7 (2026-12-05)

Baseline (bench variant copy v4): **0.0717 ms** (bench.cu at B=64, S=4096;
the bench carries its own kernel copies so the shipped solve() was probed
directly). Pathology: THREE per-call `cudaMalloc`/`cudaFree` pairs for the
chunk scratch. Fixed with one packed cached workspace. Shipped solve():
**0.0432 ms (-40%)** — the malloc/free pairs were a huge fraction of this
tiny kernel's wall. CUDA harness bar PASS.
