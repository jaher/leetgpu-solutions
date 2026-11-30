# Mojo Transcript — Multi-Head Attention (LeetGPU #12, hard)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulation.

## Design

One THREAD per (head, query row) — flat decode head = t // N,
i = t % N; three passes over the head's N keys (rowmax; denominator
in its OWN pass per the GQA #80 lesson; output per dk element with
scores recomputed). Column offsets off = head·dk honored at every
q/k/v access. Self-checks 5 shapes (both statement examples, dk=2
scalar path, 16×64×4, 64×256×8) against an fp64 host reference at
1e-4 — the perf shape (1024×1024×16) is host-prohibitive and stays
in the CUDA/spec2 paths.

## Development

### Attempt 1: passed first try

The GQA #80 two-pass template plus the paged-attention #86 flat
(h, i) decode — both established patterns, no new bug classes. The
statement examples verified exactly.

## Result

PASS all 5 self-check shapes. Files:
solutions/multi-head-attention/multi_head_attention.mojo, mojo.py.
Verified with harness/test_phase2.py mojo multi-head-attention and
tests/run_exercise.sh multi-head-attention.
