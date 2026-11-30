# Triton Transcript — GRPO Surrogate Loss (LeetGPU #109)

## Goal

Phase-2 Triton port of the GRPO objective: group-normalized advantages
(POPULATION std over G, +1e-8), clipped surrogate min(r·A, rc·A), k3
KL penalty K = exp(d) − d − 1 with d = log_ref − log_pi; output[0] =
−mean(L − β·K) over B·G·S. fp32 inputs, fp64 scalar reduction, tol
1e-4+1e-4. Perf B=64, G=16, S=4096 (4.19M tokens).

## Design

Three kernels:

1. `_adv_kernel` — one program per prompt: fp64 population mean/var
   over the G rewards, A[b,g] = (R−mu)/(sigma+1e-8) to scratch
   (masked lanes zeroed via where(gm, ...) — the min-p #104 lesson).
2. `_partial_kernel` — per-4096-chunk fp64 partials over the flattened
   tokens; A gathered via idx // S (each response's advantage
   broadcast to its S tokens); the token math in fp32 (ratio/clamp/
   min/K — the spec guarantees both log diffs in [−16, 16] so all
   exps are finite), then `term = where(m, term, 0.0)` before the
   fp64 chunk sum.
3. `_fold_kernel` — fp64 fold dividing by N (the dpo #108 lesson:
   divide by the ELEMENT count, not the chunk count).

## Development

### Attempt 1: passed first try

All 7 spec cases pass: the statement example (−0.17563), flat rewards
(σ=0 → A=0 via the 1e-8 guard — no NaN), zero beta, G=2 minimum,
logit extremes (±16), moderate, and perf-lite 64×16×1024. The
accumulation-order and masked-lane lessons from #104/#107/#108 were
applied pre-emptively.

## Result

PASS all 7 shapes. Files: solutions/grpo-surrogate-loss/triton.py.
Verified with harness/test_phase2.py triton grpo-surrogate-loss and
tests/run_exercise.sh grpo-surrogate-loss.
