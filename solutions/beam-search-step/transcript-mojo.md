# Mojo Transcript — Beam Search Step (LeetGPU #98, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics: per batch, K descending top-K with
parent/token decomposition.

## Design

One THREAD per batch (grid (B,), block_dim=1): K sequential rounds;
each round scans the (K, V) tile scalar-wise for the max candidate
whose taken-flag is clear (thread-private flag array), writes the
triple, and flags the winner. No atomics — all state is
thread-private. Self-checks 5 shapes (K=1 minimal, 3×2×2, 2×4×8,
4×8×128, 8×4×255 non-pow2) against a host reference (per-batch
insertion top-K over all candidates). The perf-size case is validated
in the CUDA/spec2 paths.

## Development

### Attempt 1: host-reference insertion sort corrupted the list

The first reference draft had TWO shift loops — a leftover
`while j > 0` pre-shift that ran before the real slot search and
duplicated entries, shifting the list twice per insert. Symptom: case
1 (K=1, V=8) wanted (0,7)/-0.958 but the reference returned (0,5)'s
score... actually the KERNEL was right and the reference wrong — got
(0,5) -0.83 was the true max. Removing the leftover loop wasn't
enough (attempt 2):

### Attempt 2: K=1 insertion degenerates to last-wins

The `while slot > 0 and best_s[slot-1] < c` slot scan compares the
INCUMBENT'S PREDECESSOR, not the incumbent — at K=1, slot starts at 0,
the guard can't fire (slot-1 = -1 would read OOB anyway), and every
candidate overwrites best_s[0] unconditionally: last-candidate-wins.
Fixed by scanning from the tail for the first slot whose incumbent
itself is < c (`while slot < K and best_s[slot] >= c: slot += 1`) —
no OOB edge, works for all K.

### Lesson

Insertion into a fixed-size sorted list: the slot test must compare
the element AT the slot. Guard-based scans of the form
`while slot > 0 and a[slot-1] < c` silently break at the boundary
size (here K=1, the FIRST spec case) — the minimal case is exactly
where boundary bugs live, which is why it's first in the case list.

## Result

PASS all 5 self-check shapes. Files:
solutions/beam-search-step/beam_search_step.mojo, mojo.py. Verified
with harness/test_phase2.py mojo beam-search-step and
tests/run_exercise.sh beam-search-step.
