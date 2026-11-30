# Mojo Transcript — Fused Logit Penalties (LeetGPU #121)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, NO
atomics). Same semantics.

## Design

Three kernels without atomics: mark (thread per token slot; duplicate
tokens write the same 1 — benign), count (thread per (b, v) scans the
request's generated list — O(G) ≤ 512 per thread, fully parallel over
V), penalty (thread per (b, v), three ordered branches). Self-checks
4 shapes (statement example, random, non-pow2 V=33, all-padding)
against a host reference.

## Development

Four bugs, in the order found:

1. `out` reserved parameter name (5th hit of that rule) → outb.
2. mark's bounds guard was a tautology (`t < b·PG + PG`) — grid
   over-allocation wrote seen at b beyond B: CUDA_ERROR_ILLEGAL_ADDRESS.
   Fixed with an explicit slots parameter.
3. Data generation produced token == V (`%(V+2)-1` → range [−1, V]) —
   out-of-range ids corrupted the next batch's seen row. Fixed to
   `%(V+1)-1` → [−1, V−1] per the spec's id constraint.
4. The prompt read used the flat slot index t (stride P+G) instead of
   b·P + s — batch 1 read garbage prompt tokens (the conv1d #90
   flat-decode lesson: every per-row stride must be honored in the
   offset math, not just the decode).
5. dseen was never zeroed — mark only writes 1s, so unwritten slots
   held garbage and spurious repetition penalties applied (same
   caller-prefill contract as spec-decode #87).

### Lesson

A new problem shape (flat token lists + per-row vocab scratch) hits
the same three bug classes: reserved names, flat-decode strides, and
caller-prefill contracts. The checklist now catches all three before
first run — but only because each one was paid for.

## Result

PASS all 4 self-check shapes. Files:
solutions/fused-logit-penalties/fused_logit_penalties.mojo, mojo.py.
Verified with harness/test_phase2.py mojo fused-logit-penalties and
tests/run_exercise.sh fused-logit-penalties.
