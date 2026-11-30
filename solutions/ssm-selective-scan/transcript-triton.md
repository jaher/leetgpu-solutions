# Transcript — ssm-selective-scan (Triton, GB10 / sm_121)

**Problem (#94, medium):** Mamba selective scan — per (b, d) linear
recurrence over N state channels: h_t[n] = exp(delta·A[d,n])·h_{t−1}[n]
+ delta·B[b,t,n]·u[b,t,d]; y = Σ_n C·h + skip·u; h_{−1} = 0. fp32,
tol 1e-3. Perf B=4 T=4096 D=512 N=16.

## Design

Thread-per-(b, d) sequential scan — the #110 GAE pattern: one
program per (b, d) pair (B·D programs) walks all T steps carrying
the N-wide state in registers (BD = next_pow2(N) ≤ 64 padded row,
masked lanes idle). Per step: `abar = exp(dt * a)` recomputed in
fp64 (delta ≥ 0, A < 0 → abar ∈ (0,1], no overflow), state fold
`h = abar*h + dt*bt*ut`, then `y = Σ ct·h + sk·ut` via a masked
rowsum, stored directly. The T loop is inherently serial (the
recurrence); parallelism is B·D·N-wide within each step.

The PyTorch variant is the same recurrence batched over (D, N)
per (b, t) — 8192 sequential steps of a fused multiply-add at
most.

## Spec harness (`harness/specs2/ssm-selective-scan.py`)

fp64 reference (per (b, t) batched state update), 11 cases
mirroring the CUDA spec's (B, T, D, N, seed, kind) tuples: single
token, zero u, zero delta (identity recurrence — h accumulates
delta·B·u = 0), non-pow2 T=30/D=12, d_state=16, realistic 4×256×64,
and the statement example (verified: y rows [1,0]/[0,1]/[2.368,
2.368]/[0.599, 0.555]).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh ssm-selective-scan --skip-cuda
PASS ssm-selective-scan (triton:PASS pytorch:PASS mojo:PASS )
```
