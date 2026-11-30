# Triton Transcript — Hadamard Transform (LeetGPU #103, medium)

## Goal

Phase-2 Triton port of the orthonormal Walsh–Hadamard transform per
row (QuaRot/QuIP# activation rotation): butterfly stages h=1..N/2 with
(a, b) → (a+b, a−b), then /√N. N power of two ≤ 4096, fp32, tol
atol=rtol=1e-4. Perf B=8192, N=4096.

## Design

One program per row (grid (B,), 8 warps), BN = max(1024, N) lanes
holding the whole row in registers: each stage computes the partner
lane index as `r ^ h` (XOR on the lane vector — exactly the butterfly
schedule in index space), gathers the partner's CURRENT value with
tl.gather (register-tensor lane indexing, the linear-recurrence #82
lesson), and updates: `y = where(is_right, yp − y, y + yp)` where
is_right = (r & h) != 0. The XOR-partner formulation makes both sides
of each pair consistent from a single gather. Final store divides by
sqrt(N·1.0) (N is a runtime int arg — N.to() isn't valid on it).

## Development

### Attempt 1: one fix — N.to() on a runtime int

The first draft wrote tl.sqrt(N.to(tl.float32)) — N is an int scalar
arg without tensor methods. N * 1.0 promotes to float for tl.sqrt.
Also removed a leftover placeholder idx line from the draft. Second
run: all 12 spec cases pass (3 handmade incl. N=1 identity rows and
the statement example [5, −1, −2, 0]; 8 random sizes up to 64×4096,
plus dense-Hadamard matrix cross-check at N=8).

## Result

PASS all 12 shapes. Files: solutions/hadamard-transform/triton.py.
Verified with harness/test_phase2.py triton hadamard-transform and
tests/run_exercise.sh hadamard-transform.
