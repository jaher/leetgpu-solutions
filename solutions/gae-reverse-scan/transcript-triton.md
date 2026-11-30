# Triton Transcript — Parallel Reverse Scan / GAE (LeetGPU #110)

## Goal

Phase-2 Triton port of GAE: delta[t] = r[t] + γ·V[t+1] − V[t] (zero
bootstrap at t = S−1), then the reverse scan A[t] = δ[t] + c·A[t+1]
with c = γλ. fp32, fp64 reference, tol atol=rtol=1e-3. Perf B=64,
S=4096.

## Design

One program per batch row (grid (B,), 1 warp): scalar reverse carry
loop from t = S−1 to 0 — rows are independent so B programs run in
parallel; the next-value load is unconditional with a clamped index +
where mask (branch arms with exact dtype agreement are fragile — the
adder-transformer #76 lesson). Two kernel arguments: gamma (for the
delta) and c (for the carry).

## Development

### Attempt 1: register-tile doubling scan — tl.gather unreliable at multi-warp widths

The first design (two-level chunk scan with in-register Hillis-Steele
via tl.gather, the #82 structure mirrored right-to-left) produced
garbage at S ≥ 128 — values like 4.5e19 at S=128 with num_warps=8,
consistent with uninitialized register reads across the gather. A
numpy simulation of the same lane algorithm (with the correct
reversed lane→t mapping — the first sim had the mapping itself
backwards and briefly framed a correct algorithm as wrong) proved
the LOGIC sound, so the failure is in tl.gather's multi-warp lane
indexing on this build. #82 got away with it at BLK=128/warps=4;
here even 64-lane gathers misbehaved. Restructured to the scalar
thread-per-row pattern (the 2d-fft/#82-mojo template) — B ≤ 256 rows
in parallel, S sequential steps each.

### Attempt 2: gamma vs c in the delta

The scalar version still failed everywhere with ~0.1–0.6 errors that
GREW toward t=0: the delta was computed as r + c·V[t+1] − V[t] —
but the recurrence needs GAMMA on the next-value term and c only in
the carry. (The pytorch solve had gamma correct from the start; the
hand-simulated example [3.308, 4.24, 4.2, 2.0] caught it only
because the spec2 reference is exact.) Fixed by passing both
constants.

### Attempt 3: PASS

All 14 spec cases pass.

## Result

PASS all 14 shapes. Files: solutions/gae-reverse-scan/triton.py.
Verified with harness/test_phase2.py triton gae-reverse-scan and
tests/run_exercise.sh gae-reverse-scan.
