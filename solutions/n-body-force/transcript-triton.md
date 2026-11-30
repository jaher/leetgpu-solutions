# Triton Transcript — N-body Gravitational Force (LeetGPU #101, medium)

## Goal

Phase-2 Triton port of softened N-body forces: F_i = Σ_j m_j·(r_j−r_i)/
(|r_j−r_i|²+ε²)^{3/2}, ε=1e-3, all pairs (self term zero naturally).
fp32, tol atol=rtol=1e-2 (fp64 reference). Perf N=8192 (67M pair
interactions).

## Design

One program per target body i (grid (N,), 8 warps): stream all N
sources in BJ=1024 chunks — per chunk load (x,y,z,m) with masks, form
the r-difference against i's position (loaded once as scalars), compute
d2 = rx²+ry²+rz²+ε², denom = d2·sqrt(d2), weight w = m/denom, and
accumulate fx/fy/fz as masked tl.sum reductions into scalar fp32
accumulators. The j==i term contributes w·0 = 0 naturally (no explicit
skip — the softened denominator keeps it finite: 0/(ε²)^{3/2} = 0).

O(N²) total work, perfectly parallel over i; no atomics, no shared
memory needed at these sizes.

## Development

### Attempt 1: passed first try

All 11 spec cases pass: 4 handmade (single body → zero force, two
bodies on the x-axis, three-body mix, four coincident bodies at the
origin — the ε-softening stress case where all r-diffs are 0), the
statement example ([0, 0.024, 0.032] / [0, −0.048, −0.064] exactly),
and 6 random sizes (16→1024).

## Result

PASS all 11 shapes. Files: solutions/n-body-force/triton.py. Verified
with harness/test_phase2.py triton n-body-force and
tests/run_exercise.sh n-body-force.
