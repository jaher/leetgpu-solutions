# Triton Transcript — Min-P Sampling (LeetGPU #104, medium)

## Goal

Phase-2 Triton port of batched min-p sampling: stable softmax per row,
mask e < min_p in the e domain (the reference compares exp(z − rowmax)
against min_p directly), renormalize; masked positions exactly 0, rows
sum to 1. fp32, tol atol=rtol=1e-5 (fp64 reference). Perf B=64,
V=128000.

## Design

One program per row (grid (B,), 8 warps, BV=4096), three chunked
passes over V: row max → exp+mask+fp32 denominator → recompute exp and
store e/denom. exp recomputed rather than stored (V ≤ 200k scratch
not worth it). Masked-out and out-of-range lanes must BOTH zero:
`e = tl.where(vm & (e >= min_p), e, 0.0)` — the keep-condition form.

## Development

### Attempt 1: keep-direction inverted for out-of-range lanes

First draft used `where(vm & (e < min_p), 0.0, e)` — for lanes
beyond V, vm is false so the condition is false and e stays
exp(0 − m) = exp(−m), which can exceed min_p and pollutes the
denominator (64×4096 case: garbage mass diluted the true max token's
probability 0.26 vs 1.0). The memory rule ("masked lanes: other
values flow into all downstream math — use identities") applies to
where() conditions too: write the KEEP condition, not the drop
condition.

### Attempt 2 (after the keep fix): case 3 NaN — spec dtype bug, not kernel

With V=6 the row produced all-NaN after any prior launch. Root cause:
the spec's case-3 handmade logits were built from an ALL-INTEGER
Python list → torch.tensor inferred int64 — the kernel loaded int64
bits as float32 garbage (exp overflow → inf/inf = NaN). The fp64
reference converted int64→double correctly, so check() blamed only
the kernel. Fixed with .float() in the spec. (The int64 tensor also
explains the eerie state-dependence: fresh hand-built float tensors
of identical values worked.)

### Attempt 3: PASS

All 11 spec cases pass (tied maxima, min_p=0, 0.99 near-1, all-zero
logits, peaked spikes, 64×128000 perf).

## Result

PASS all 11 shapes. Files: solutions/min-p-sampling/triton.py.
Verified with harness/test_phase2.py triton min-p-sampling and
tests/run_exercise.sh min-p-sampling.
