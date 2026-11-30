# Mojo Transcript — Shared-Prefix Cascade Attention (LeetGPU #88)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulation.

## Design

One THREAD per (b, h, suffix query i) — flat index decoded as
b = t // (L·H), h = rem // L, i = rem % L — three passes over the
concatenated key set (rowmax; denominator in its OWN pass per the GQA
#80 dsum-scope lesson; output per d with scores recomputed). Prefix
K/V selected by `j < P` branch (Kp/Vp head-indexed), suffix otherwise.
Self-checks 5 shapes (statement example, single-query, P=0 causal,
zeros uniform, 4×4×256×64×64) against an fp64 host reference at 1e-4.
The perf-size case (8×8×1024×128×128) is host-reference-prohibitive
and stays in the CUDA/spec2 paths.

## Development

### Attempt 1: guard missing B — half the queries skipped

The kernel's bounds check was `t < H*LH` with LH = L·H — B never
entered (not even a kernel parameter). For the statement case
(B=2, H=1, L=2): only t < 2 ran, so sequence 1's queries stayed 0.0
(flat indices 4–7 unwritten). Fix: pass B, guard `t < B*LH`.

### Attempt 2: PASS

All 5 self-check shapes pass.

### Lesson

Flat-index decode guards must bound the FULL decode: t < B·H·L, not
any single-factor subproduct. The unwritten-tail signature (exact
zeros / sentinel at the highest flat indices) points straight at a
guard that's too tight — check the guard's algebra against the
launch count first.

## Result

PASS all 5 self-check shapes. Files:
solutions/shared-prefix-attention/shared_prefix_attention.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
shared-prefix-attention and tests/run_exercise.sh
shared-prefix-attention.
