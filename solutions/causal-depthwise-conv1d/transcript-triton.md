# Triton Transcript — Causal Depthwise Conv1d (LeetGPU #90)

## Goal

Phase-2 Triton port of causal depthwise conv1d over (B, L, D)
channels-last: out[b,l,d] = bias[d] + Σ_k w[d,k]·x[b, l+k−(K−1), d]
with src < 0 skipped. fp32, fp64 reference, tol 1e-4. Perf B=8,
L=2048, D=4096, K=4.

## Design

One program per (batch, l-block) covering ALL D channels in BD=256
chunks: the K taps (≤ 8) each load a (BL, BD) x-tile at row src = l+k−
(K−1) (masked src ≥ 0) and scale by w[d, k] broadcast across the l
axis — channels-last makes the d-axis loads coalesced. Bias added in
the store sweep.

## Development

### Convention note (verified, not assumed)

The doc's formula w[d,k]·x[l−k] and the CUDA harness's src = l+k−(K−1)
disagree for asymmetric kernels (the doc's own example output matches
the doc, not the harness). The harness is what grades; F.conv1d with
left-pad K−1 and the UNflipped weight is exactly equivalent to the
harness (Σ w[k]·x[l+k−(K−1)] = Σ wt[k]·xp[l+k] with xp left-padded) —
cross-verified across all 11 spec shapes. The spec2 reference carries
the harness convention; the doc's handmade example is excluded from
the spec.

### Attempt 1: passed first try

All 11 spec cases pass (K=1 minimal, L<K partial first output, zeros
input, non-pow2, realistic 2×256×128×4).

## Result

PASS all 11 shapes. Files:
solutions/causal-depthwise-conv1d/triton.py. Verified with
harness/test_phase2.py triton causal-depthwise-conv1d and
tests/run_exercise.sh causal-depthwise-conv1d.
