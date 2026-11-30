# Attention with Sinks — Mojo (LeetGPU #112, medium)

Target: `python3 harness/test_phase2.py mojo attention-with-sinks`
(= `mojo solutions/attention-with-sinks/attention_with_sinks.mojo`,
self-checked against an fp64 host reference over the same inputs).
Result: **PASS, 6/6 self-check cases** (4x4 statement, 1x8, 16x16
ns=16, 16x16 ws=1, 64x128, 128x64).

## Kernel layout

`sinks_kernel2` — one thread per (query row, output column), fp64
throughout:

- Allowed range as two segments: sinks `[0, min(ns, i+1))`, window
  `[max(ns, i-ws+1), i]` (window lo clamped to ns and 0).
- Pass 1: running max over both segments (score dot recomputed per
  column — the #96 redundancy pattern; all columns of a row need the
  same scores, recomputing per column needs no shared state, no
  atomics, no scratch allocation).
- Pass 2: z = Σ exp(score − m) and the column's own V-accumulator.
- Final divide; fp32 store.

## Mojo 1.2 conventions applied

- The first draft had a thread-per-row kernel needing a per-row
  d-wide scratch — device scratch allocation doesn't exist on this
  driver path (register arrays are also unavailable). Deleted in
  favor of the thread-per-(row, column) layout.
- `Pointer[Float64, MutAnyOrigin].alloc(...)` doesn't exist either —
  moot once the scratch kernel was dropped.
- All device scalars `Int32(...)`/`Float32(...)`; loop indices
  `Int(...)`.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
attention-with-sinks --skip-cuda` →
`PASS attention-with-sinks (triton:PASS pytorch:PASS mojo:PASS)`.
