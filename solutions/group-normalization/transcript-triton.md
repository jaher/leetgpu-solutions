# Triton Transcript — Group Normalization (LeetGPU #105)

## Goal

Phase-2 Triton port of GroupNorm (N, C, H, W) into G contiguous
channel groups: per (n, g) mean/var over (C/G)·H·W (E[x²] − mean²
form matching the reference), normalize, apply per-channel gamma/beta.
fp32, tol atol=rtol=1e-4 (fp64 reference, cross-checked against
torch F.group_norm). Perf N=8, C=512, H=W=64, G=32.

## Design

One program per (batch, group) — grid (N, G): the group's elements
are contiguous ((C/G)·H·W), so pass 1 chunk-loads (BG=1024) and
accumulates s/ss in scalar fp32; pass 2 re-loads, normalizes, and
applies gamma/beta with the within-group channel index c = ii // HW
(gamma/beta indexed g·cg + c). No cross-program reduction needed —
each group is one program's exclusive range.

## Development

### Attempt 1: passed first try

All 10 spec cases pass (statement example's ±1 channel means,
G=1 layernorm-like, G=C instance-norm-like, zeros, non-pow2 3×12×7×7
G=4, non-square H≠W, perf-shape lite). The batch-normalization (#40)
and fused-rms (#83) reduction templates carried over directly; the
E[x²]−mean² form (single pass over s/ss) matches the CUDA reference
exactly.

## Result

PASS all 10 shapes. Files: solutions/group-normalization/triton.py.
Verified with harness/test_phase2.py triton group-normalization and
tests/run_exercise.sh group-normalization.
