# Mojo Transcript — Paged KV-Cache Attention (LeetGPU #86, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics: paged gather + full-softmax decode attention,
fp64 accumulation.

## Design

Two kernels, one thread per (sequence, head) — grid (batch, ⌈H/256⌉)
with 256 lanes (the GQA #80 two-pass rowmax/output template, plus the
paged gather):

1. `rowmax_kernel`: streams the sequence's context via the block table,
   computes the row max of scale·Q·K.
2. `attn_kernel`: denominator pass (Σ exp(sc−m)) then the output pass
   per d element (softmax-weighted V) — the denominator lives in its
   OWN pass (the GQA dsum-scope lesson).

Int32 table/context entries cast to Int at every index site (Mojo 1.2
rule). The block table is filled with a stride-7 rotation modulo pool
— deterministic, collision-free within a sequence, and it scatters
physical blocks so the table path is actually exercised. Self-checks
5 shapes (including ragged ctx=6/B=4 and ctx=30/B=16) against an fp64
host reference at the harness 1e-3+1e-3 tolerance.

## Development

### Attempt 1: passed first try

The two-pass template plus paged indexing compiled and passed all 5
self-check shapes on the first run. The per-(s,h) thread owns its whole
output row — no atomics, no inter-thread races; the only cross-kernel
state is the (batch, H) rowmax scratch.

## Result

PASS all 5 self-check shapes. Files:
solutions/paged-attention/paged_attention.mojo, mojo.py. Verified with
harness/test_phase2.py mojo paged-attention and
tests/run_exercise.sh paged-attention.
