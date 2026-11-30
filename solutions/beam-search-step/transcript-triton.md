# Triton Transcript — Beam Search Step (LeetGPU #98, medium)

## Goal

Phase-2 Triton port of one beam-search decoding step: per batch, top-K
over cand[k,v] = beam_scores[k] + token_logprobs[k,v], sorted
descending; parent = flat//V, token = flat%V. Scores tol 1e-4, indices
exact (distinct scores — no tie-break). Perf B=16, K=8, V=50000.

## Design

K sequential single-round kernel launches (K ≤ 32): round j runs one
program per batch that chunk-scans the whole (K, V) candidate tile
(BV=4096 lanes, tl.max/tl.argmax per chunk with a running best) over
candidates NOT yet chosen (bool-mask tensor), writes
(score, parent, token) at position j, and marks the winner in the
mask. Total work K²·V per batch — 32×400k = 12.8M ops at perf size,
amortized fine. The mask lives in one (B, K, V) int32 tensor; winners
are distinct (distinct scores), so the mark-store has no race.

argmax semantics: tl.argmax returns the FIRST max index within a chunk
— irrelevant here (distinct scores) but worth noting for tie-sensitive
reuses.

## Development

### Attempt 1: single-kernel all-K design — masking dead end

The first draft tried one program per batch doing all K rounds with
in-register masking of prior winners — masking a previously chosen
flat index inside the chunk loop requires an O(K) membership check per
candidate, which doesn't vectorize. Discarded for the K-launch round
design (launch overhead is negligible at K ≤ 32).

### Attempt 2: round kernels — PASS first try

All 8 spec cases pass, including K=1 minimal, V=2 tiny, non-pow2
V=255/1003, and 16×8×20000 perf-lite.

## Result

PASS all 8 shapes. Files: solutions/beam-search-step/triton.py.
Verified with harness/test_phase2.py triton beam-search-step and
tests/run_exercise.sh beam-search-step.
