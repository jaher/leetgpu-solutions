# Mojo Transcript — Group Normalization (LeetGPU #105)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulation.

## Design

One THREAD per (batch, group): grid (N, ⌈G/256⌉) with 256 lanes,
guarded `if g < G` — the group's (C/G)·H·W contiguous elements
accumulated in fp64 (s, ss), then the normalize+affine sweep.
Self-checks 6 shapes (statement example, G=1, G=C, zeros, non-pow2,
non-square) against an fp64 host reference at 1e-4.

## Development

### Attempt 1: missing g < G guard — OOB group writes

First draft launched 256 lanes per (N, ⌈G/256⌉) grid but never
guarded g < G: threads 1..255 computed groups 1..255 and read/wrote
way past the tensors' end (g·cg·HW offsets). Symptom: case 2 (G=1)
had 125/256 cells wrong with a CONSTANT wrong value (1.212 — an OOB
lane's garbage landing in valid memory), while case 1 (G=2) passed
by allocator slack luck. Fix: pass G to the kernel and guard.

### Attempt 2 (before the guard, during authoring): UInt64 × Float64
type error — `(rng >> 33) % 1000 / 1000.0 * (gb - gs)` mixes UInt64
into Float64 math (the #77 lesson — explicit Float64 casts) — plus
the ceildiv import.

### Attempt 3: PASS

All 6 self-check shapes pass.

### Lesson

Every grid-oversubscribed Mojo kernel needs its bounds guard —
grid_dim=(N, ⌈G/256⌉) with block_dim=256 means ⌈G/256⌉·256 ≥ G lanes
want to run. The changed-kernel guard is the same discipline as
Triton's `mask=rm < M`, but Mojo gives no mask parameter — the if is
the only protection, and OOB writes here corrupt NEIGHBOR tensors
(constant-value corruption across many cells was the tell).

## Result

PASS all 6 self-check shapes. Files:
solutions/group-normalization/group_normalization.mojo, mojo.py.
Verified with harness/test_phase2.py mojo group-normalization and
tests/run_exercise.sh group-normalization.
