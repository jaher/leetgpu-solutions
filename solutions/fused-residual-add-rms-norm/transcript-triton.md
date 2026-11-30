# Triton Transcript — Fused Residual Add + RMS Norm (LeetGPU #83, medium)

## Goal

Phase-2 Triton port of the LLM pre-sublayer fused op: z = x + residual;
out[i,j] = z[i,j]/sqrt(mean(z_i²)+eps)·w[j], fp32, per-row over C,
tol atol=rtol=1e-4 (fp64 reference). Perf N=4096, C=4096.

## Design

One program per row (grid (N,), 8 warps), two passes over C in BC=1024
chunks:

1. Accumulate Σ z² in a scalar fp32 (tl.sum per chunk; z = x+r computed
   on the fly, never materialized).
2. Re-load x/residual, re-add, scale by inv = 1/sqrt(s2/C + eps) and
   w, store.

The recompute-in-pass-2 costs one extra x/r read but avoids materializing
z — exactly the fusion the problem asks for. Row base is cast to int64
(row.to(tl.int64) * C) so the 512×4096 case (and the full 65536²
constraint) stays in range.

## Development

### Attempt 1: passed first try

The two-pass row-reduction structure is the same as layer-normalization
(#22); only the statistic changed (mean-of-squares + eps instead of
mean/var pair) and the weight multiply moved inside the second pass.
All 8 spec shapes (including N=1,C=1 and the zero-x case) passed
immediately.

## Result

PASS all 8 shapes. Files:
solutions/fused-residual-add-rms-norm/triton.py. Verified with
harness/test_phase2.py triton fused-residual-add-rms-norm and
tests/run_exercise.sh fused-residual-add-rms-norm.
