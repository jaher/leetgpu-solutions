# Triton Transcript — DPO Sequence Loss (LeetGPU #108)

## Goal

Phase-2 Triton port of the DPO loss: output[0] = mean(softplus(−z)),
z = β·((ℓ⁺−ℓ⁻) − (ℓ⁺ref−ℓ⁻ref)), with the STABLE softplus split
(z ≥ 0 → log1p(exp(−z)); z < 0 → −z + log1p(exp(z)) — the z < 0
branch overflows a naive exp at |z| ~ 500, and the CUDA spec has
z = −500 cases). fp32 inputs, fp64 scalar reduction, tol 1e-5+1e-5.
Perf B=65536.

## Design

Two-kernel partials reduction (ppo #107 template): per-4096-chunk
fp64 partial sums with the stable split in-kernel (fp64 math keeps
exp(z) finite up to z ≈ −745, so even the −500 case stays exact);
then an fp64 fold dividing by B (not NP — the ppo kernel divided by
N, this one initially divided by the chunk count).

## Development

### Attempt 1: fold divided by NP — 4096× scale error

Case 5 (B=65536, NP=16) returned 3307.9 = the raw SUM (0.8076 × 4096
per-chunk sum ÷ 16 — the divisor was the chunk count, not B).
Symptom: got/want ratio ≈ BLK·NP/B... exactly Σ_chunks/(NP) vs
Σ/B. Fixed by passing B to the fold and dividing by B.

### Attempt 2: masked lanes contributed softplus(0) = log(2)

For B=64 with BLK=4096, the 3932 masked lanes load z = 0 (other=0.0)
and the stable split gives log(2) each — the partial carried ~2724 of
garbage mass (case 4: got 44.36 vs 0.69). Exactly the min-p #104
lesson: `sp = tl.where(m, sp, 0.0)` — masked lanes must be zeroed
AFTER the elementwise math, because identities at the load level
(other=0) don't stay identities through exp/softplus.

### Attempt 3: NP*1.0 promotion (runtime int has no .to()) — then PASS

All 7 spec cases pass: example 0.67002, z=0 → log 2, z=+500 → 0,
z=−500 → 500 (naive-exp overflow case), ref margins, moderate,
B=65536 perf.

## Result

PASS all 7 shapes. Files: solutions/dpo-sequence-loss/triton.py.
Verified with harness/test_phase2.py triton dpo-sequence-loss and
tests/run_exercise.sh dpo-sequence-loss.
