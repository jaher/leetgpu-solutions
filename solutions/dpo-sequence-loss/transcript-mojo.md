# Mojo Transcript — DPO Sequence Loss (LeetGPU #108)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 reduction, stable softplus via the
std.math log1p + exp.

## Design

Two kernels: partial_kernel — one thread per 4096-entry block, fp64
block sum with the z ≥ 0 / z < 0 split as if-branches; fold_kernel —
thread 0 folds partials and divides by B. Self-checks 5 shapes
(statement example exact 0.67002, 1k and 64k random, z=+500 → 0,
z=−500 → 503.5 exercising the overflow branch) against an fp64 host
reference at 1e-6.

## Development

### Attempt 1: passed first try

The z-tiny (−500) case was added to the self-check after the initial
4 (the CUDA spec's overflow-branch case) — the stable branch handled
it exactly (503.5, no inf/nan). The Triton bugs (divide-by-NP,
masked-lane log(2)) were fixed in that path first; the Mojo structure
(partials + fold with an explicit B parameter and only-valid-lane
accumulation via `if idx < B`) avoided both by construction — the
block loop skips OOB indices entirely rather than relying on masks.

## Result

PASS all 5 self-check shapes. Files:
solutions/dpo-sequence-loss/dpo_sequence_loss.mojo, mojo.py. Verified
with harness/test_phase2.py mojo dpo-sequence-loss and
tests/run_exercise.sh dpo-sequence-loss.
