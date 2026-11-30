# Mojo Transcript — Variable-Length Causal Attention (LeetGPU #102)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate.

## Design

One THREAD per query token (grid (T,), block_dim=1): the thread scans
cu_seqlens (device memory, S ≤ 256) for its sequence, then runs
three passes over its allowed keys [st, st+p] — rowmax, denominator
(its OWN pass, the GQA #80 dsum-scope lesson), output per d element
with scores recomputed. Lengths passed as scalar Int parameters
(grouped-gemm #99 lifetime lesson); cu built host-side inside
run_case. Self-checks 7 shapes (statement-like 1/8/3-5-2-4, 5 mixed,
zeros, negatives, many-short + one-long 2×8+200) against an fp64 host
reference at 1e-4.

## Development

### Attempt 1: lane-split rowmax — invalid, discarded

The first draft split d across 8 lanes per token (thread per (token,
d-chunk)) for the rowmax pass — but a max over PARTIAL dots is not
the max over the full dot; the scratch draft even carried a leftover
placeholder multiply before I discarded the whole lane-split design.
Corrected to one thread per token computing full-d dots (slower per
token, trivially correct; T threads give the parallelism).

### Attempt 2: host output buffer sized maxn*256 — "not enough data in src"

The enqueue_copy back to the host failed: ho was allocated at a fixed
maxn·256 while do_ held only T·d elements — dst bigger than src.
Fixed by right-sizing all host buffers to n = T·d (and moving `var n`
above the allocations — declaration order matters in Mojo, unlike
Python hoisting).

### Attempt 3: PASS

All 7 self-check shapes pass.

### Lesson

enqueue_copy's "not enough data in src" = dst larger than src: when
self-check buffers are sized for the biggest case but filled per
case, size every host buffer from the case's actual n. And scalar
parameters beat pointer passing for small fixed data (the #99 lesson
holding).

## Result

PASS all 7 self-check shapes. Files:
solutions/varlen-causal-attention/varlen_causal_attention.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
varlen-causal-attention and tests/run_exercise.sh
varlen-causal-attention.
