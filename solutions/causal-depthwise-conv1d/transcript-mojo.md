# Mojo Transcript — Causal Depthwise Conv1d (LeetGPU #90)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 K-tap fold per output element.

## Design

One THREAD per (b, l, d) — flat index decoded bi = t // (L·D), then
l, d — with the K-tap causal dot (src = l + k − (K−1), skipped when
negative) plus bias[d]. Grid sized B·L·D / 256. Self-checks 6 shapes
(K=1, L<K, small, pow2, non-pow2, 2×256×128×4) against an fp64 host
reference at 1e-5.

## Development

### Attempt 1: module-level var — not supported

Held B in a module-level `var B_grid` — Mojo 1.2 forbids global
variables entirely ("move into a function body or use comptime").
Passing B as a kernel parameter (Nb) is the clean route.

### Attempt 2: flat decode dropped the batch index

The first decode was l = t // D, d = t % D with output offset
l·D + d — no b anywhere: every batch's threads wrote the SAME flat
rows (case 3's 8 bad cells; batch-1 threads overwrote batch-0 rows
and vice versa). Fixed with the full decode bi = t // LD, l = rem //
D, d = rem % D and (bi·L + src)·D + d offsets.

### Attempt 3: grid sized L·D, missing B — batch 1 unwritten

After the decode fix, exactly half the tensor (flat 512+ = batch 1)
stayed 0.0: the launch grid was ceildiv(L·D, 256) blocks — B never
entered. Fixed: nthreads = B·L·D.

### Lesson

Three flavor-of-the-same bug in one kernel: B fell out of the guard,
the decode, AND the grid. When a problem adds a leading batch axis to
a per-(l, d) kernel, audit all THREE sites (grid, guard, decode) for
the new axis — the flat-index discipline from shared-prefix #88
(guard must bound the full decode) extends to the grid too.

## Result

PASS all 6 self-check shapes. Files:
solutions/causal-depthwise-conv1d/causal_depthwise_conv1d.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
causal-depthwise-conv1d and tests/run_exercise.sh
causal-depthwise-conv1d.
