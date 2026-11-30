# Mojo Transcript — GRPO Surrogate Loss (LeetGPU #109)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 throughout.

## Design

Three kernels: adv_kernel (thread per prompt, fp64 mean/std over G,
A scratch), partial_kernel (thread per 4096-token block, fp64 block
sum with A gathered via idx // S and the clamp/min/K branches as
if-statements), fold_kernel (thread 0, −total/N). Self-checks 4 shapes
(statement example −0.17563 exact, flat-rewards σ=0, G=2 minimum,
8×8×128) against an fp64 host reference at 1e-5. The perf shape
(64×16×4096) is the same code path, validated in the CUDA/spec2 runs.

## Development

### Attempt 1: passed first try

The #107/#108 structure (partials + fold with explicit element-count
division, valid-lane-guarded accumulation via `if idx < N`) avoided
the divisor and masked-lane bug classes by construction. The
statement example matched to ~3e-9 relative on the first run.

## Result

PASS all 4 self-check shapes. Files:
solutions/grpo-surrogate-loss/grpo_surrogate_loss.mojo, mojo.py.
Verified with harness/test_phase2.py mojo grpo-surrogate-loss and
tests/run_exercise.sh grpo-surrogate-loss.
