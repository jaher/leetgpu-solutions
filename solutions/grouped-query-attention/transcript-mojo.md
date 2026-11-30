# Mojo Transcript — Grouped Query Attention (LeetGPU #80, medium)

## Goal

Phase-2 Mojo port of GQA on the GB10 (Mojo 1.2.0, max.gpu driver path).
Same semantics: query head h -> kv head h//groups, full attention over
S keys, softmax(Q·Kᵀ/√D)·V, fp32 in / fp64 accumulation.

## Design

Two-kernel two-pass attention, one THREAD per query row (h, t) — no
atomics needed (this driver path has none):

1. `score_kernel`: streams all S keys of the mapped kv head, computes
   the row max of scale·QKᵀ, stores it in a (qh·S) scratch.
2. `attn_kernel`: recomputes scores, `exp(sc - m)`, accumulates
   `Σ w·V` per output element, divides by the row sum.

Grid (qh·⌈S/256⌉, 256): head on X, query-block on Y with
`t = block_idx.y·256 + thread_idx.x`. Scalar fp64 math widened from
fp32 loads — fine at the 1e-3 self-check tolerance. The perf-size case
(32,8,512,128) is host-checked only in the CUDA path; the Mojo
self-check runs 5 small/medium shapes (the fp64 host reference is
O(S²·D) per row, 512²·128·2 ≈ 6.7e10 flops would take minutes).

## Development

### Attempt 1: dsum ran across the d-loop — got[e] = v[e]/(e+1)

The first draft put `dsum += w` inside the j-loop but declared `dsum`
OUTSIDE the e-loop, so the denominator kept growing across output
elements: with s=1, got[e] = v[e]/(e+1) exactly (0.092 = v[1]/2,
-0.357 = v[2]/3, 0.489 = v[3]/4 — the arithmetic-progression signatures
made the diagnosis instant). The host reference had dsum in its own
loop and was correct — the fp32-LCG dump proved want == v for s=1, so
the bug was isolated to the kernel in one shot. Fix: hoist the
denominator into its own pass before the e-loop (mirroring the host
reference structure), recompute scores per pass (scores are cheap
relative to the readability win at these sizes).

### Lesson

Loop-carried accumulators that feed a DIVISOR must live in the pass
that owns them: `dsum` is a per-row scalar over j, not a per-(row,e)
value. The general form of this bug class — an accumulator declared one
loop-scope too wide — also appeared as the int8-qmm pre-pass
last-lane-wins race (every-lane-writes) and the 2d-subarray absolute-
row slot indexing (OOB via wrong scope). When a divisor is wrong by a
small integer factor, look for scope bugs first.

## Result

PASS all 5 self-check shapes (plus spec2 verification via the wrapper).
Files: solutions/grouped-query-attention/grouped_query_attention.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
grouped-query-attention and tests/run_exercise.sh
grouped-query-attention.
