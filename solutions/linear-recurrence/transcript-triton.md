# Triton Transcript — Linear Recurrence (LeetGPU #82, medium)

## Goal

Phase-2 Triton port of the SSM primitive: h[b,0]=x[b,0];
h[b,t]=a[b,t]·h[b,t−1]+x[b,t]. fp32, tol atol=rtol=1e-3 (fp64-carry
reference). Perf B=64, L=16384.

## Design

Two-level scan over the associative pair op
(a1,x1)⊕(a2,x2) = (a1·a2, a2·x1+x2):

- Level 1: one program per (batch, chunk of 128); in-chunk Hillis-Steele
  scan with register-resident (a, x) pairs, log2(128)=7 doubling steps.
  Each lane ends with the chunk-local scan value (h) and the a-product
  from the chunk start (needed by level 2 to rescale the incoming
  carry). Chunk aggregates (last lane's pair) stored to (B, NC) scratch.
- Level 2: one program per (batch, chunk) serially folds the preceding
  chunks' aggregates into a carry pair (carry_x = ca·carry_x + cx;
  carry_a = carry_a·ca), then h[t] += ap[t]·carry_x.

tl.gather (new in Triton 3.8) indexes register-tensor lanes — the key
to a correct in-register Hillis-Steele.

## Development

### Attempt 1: masked global reload of lane r−d — stale windows

First draft reloaded lane r−d from GLOBAL memory (a_ptr + r − d),
reasoning a/x are never written. That loads the ORIGINAL values, but
Hillis-Steele doubling must combine the PREVIOUS STEP's (updated)
register arrays — with originals you combine non-doubled windows and
get garbage at lane ≥ 2 for every chunk (even chunk 0, lane 3 was off;
the a=0 case passed only because the scan is the identity there —
x = a_own·x_left + x_own = x_own, which masked the bug). Diagnosis:
recompute the chunk-local scan host-side (diff 0.0 vs reference) while
the kernel's chunk-0 output was wrong → the in-chunk scan itself.

### Attempt 2: tl.gather on updated registers — PASS

Rewrote the step to index the register tensors with
tl.gather(a, idx, 0) / tl.gather(x, idx, 0) where
idx = min(max(r−d, 0), BLOCK−1); out-of-range lanes discarded by
tl.where(take, ...). All 7 spec shapes pass.

### Also fixed on the way: pair-op operand order

The first working-order attempt had x = a_left·x_own + x_left — the
correct op is x_new = a_own·x_left + x_own (the RIGHT/own a scales the
LEFT x). Symptom: every lane wrong by a swapped-coefficient factor.

### Lesson

Hillis-Steele in Triton needs register-tensor lane indexing on the
UPDATED arrays — tl.gather (3.8) is the tool; a global reload only
works for a single non-doubling step (as in prior segmented-scan
solutions where each step reread originals deliberately). And a passing
edge case (a=0) can mask a scan bug: verify the non-trivial cases
first, not the identity ones.

## Result

PASS all 7 shapes. Files: solutions/linear-recurrence/triton.py.
Verified with harness/test_phase2.py triton linear-recurrence and
tests/run_exercise.sh linear-recurrence.
