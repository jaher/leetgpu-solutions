# Mojo Transcript — Min-P Sampling (LeetGPU #104, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate.

## Design

One THREAD per row (grid (B,), block_dim=1): scalar max pass, exp+mask
(fp64) denominator pass, recompute-and-store pass. Handmade rows are
explicit Float32 stores (mode switch — the grouped-gemm #99 no-List
lesson; the int64-in-torch dtype trap also argues for explicit types).
Self-checks 6 shapes (5 handmade incl. min_p=0 plain softmax, tied
maxima, near-1, all-zero logits; LCG random 8×512) against an fp64
host reference at 1e-6.

## Development

### Attempt 1: empty Mojo list literal — parse error

A scratch `var vals = []` (leftover from a list-based fill draft)
fails to parse: "cannot emit an empty list without a contextual
type". Replaced with direct per-element stores — which also
sidesteps the dtype-inference trap that bit the torch spec (all-int
lists → int64).

### Attempt 2: PASS

All 6 self-check shapes pass first try otherwise.

## Result

PASS all 6 self-check shapes. Files:
solutions/min-p-sampling/min_p_sampling.mojo, mojo.py. Verified with
harness/test_phase2.py mojo min-p-sampling and
tests/run_exercise.sh min-p-sampling.
