# Triton Transcript — PPO Clipped Surrogate Loss (LeetGPU #107)

## Goal

Phase-2 Triton port of the PPO clipped-surrogate objective as a scalar
loss: output[0] = −mean( min(r·A, clip(r, 1−ε, 1+ε)·A) ), r =
exp(log_pi − log_pi_old). fp32 inputs; tol 1e-4+1e-4 on the SCALAR
with fp64 reference — at B·S = 4.19M an fp32 mean drifts past the bar,
so the reduction accumulates in fp64. Perf B=256, S=16384.

## Design

Two-kernel partials reduction (the mean-squared-error #21 template):
kernel 1 — one program per 4096-token chunk of the flattened (B·S),
per-token surrogate in fp32, chunk sum accumulated via
tl.sum(L.to(tl.float64)) into a per-program fp64 partial; kernel 2 —
one program folds the partials in fp64 (sized next-pow2 ≥ NP per the
second-level-reduction lesson) and writes −total/N.

## Development

### Attempt 1: passed first try

All 6 spec cases pass: the statement example (0.075 exactly), zero
clip (r clamps to exactly 1 — min(r·A, A) path), logit-extreme
(±16 log-prob gaps → exp(±32) overflow-free because clamp happens on
the ratio), all-negative advantages (min picks the less-negative
unclipped side), moderate, and the perf-lite 256×4096.

## Result

PASS all 6 shapes. Files:
solutions/ppo-clipped-surrogate-loss/triton.py. Verified with
harness/test_phase2.py triton ppo-clipped-surrogate-loss and
tests/run_exercise.sh ppo-clipped-surrogate-loss.
