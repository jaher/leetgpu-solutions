# Mojo Transcript — PPO Clipped Surrogate Loss (LeetGPU #107)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 reduction.

## Design

Two kernels: partial_kernel — one thread per 4096-token block, fp64
block sum of the surrogate (clamp via if-branches, min via
if-branches — no ternary expressions on this driver path); fold_kernel
— thread 0 serially folds the ≤ 64 partials and writes
output[0] = −total/N. exp of fp32 log-diffs widened to fp64 (fp64 exp
is supported on GPU — the adder-transformer lesson; only trig is not).
Self-checks 4 shapes (statement example exact 0.075, 1k/8k/64k random
~N(0,3) advantages with ~N(0,1) log-ratios) against an fp64 host
reference at 1e-5. The perf size 256×16384 = 4.19M is the same code
path (validated in the CUDA/spec2 runs at 256×4096 fp64-reference
cost).

## Development

### Attempt 1: passed first try (after removing a scratch placeholder)

A leftover `comptime adv4 = List[Float64, 4]` placeholder line from
the draft compiled as an unused declaration — removed before first
run. The clamp/min via if-branches follows the established
no-inline-ternary convention. All 4 shapes pass with fp64 agreement
to ~1e-8 relative.

## Result

PASS all 4 self-check shapes. Files:
solutions/ppo-clipped-surrogate-loss/ppo_clipped_surrogate_loss.mojo,
mojo.py. Verified with harness/test_phase2.py mojo
ppo-clipped-surrogate-loss and tests/run_exercise.sh
ppo-clipped-surrogate-loss.
