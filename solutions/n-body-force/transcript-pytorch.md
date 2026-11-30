# PyTorch Transcript — N-body Gravitational Force (LeetGPU #101, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): same softened-force
semantics, fp32.

## Design

Loop over target bodies i (N ≤ 65536, ≤ 65536 small tensor steps):
per step r = p − p[i] (N, 3), d2 = row-sum of squares + ε², denom =
d2·sqrt(d2), accumulate m[:, None]·r/denom[:, None] into a (N, 3)
total; forces.copy_(total) at the end. The full pairwise (N, N, 3)
diff tensor would be 51 GB at N=65536 — the per-i loop keeps the
working set at (N, 3) per step while every step is a fat fused
kernel launch.

## Development

### Attempt 1: passed first try

All 11 spec cases pass, including four coincident bodies (all r-diffs
zero — softening makes every denominator (ε²)^{3/2}, forces zero) and
the statement example verified exactly ([0, 0.024, 0.032] / [0,
−0.048, −0.064]).

## Result

PASS all 11 shapes. Files: solutions/n-body-force/pytorch.py.
Verified with harness/test_phase2.py pytorch n-body-force.
