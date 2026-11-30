# Differential Attention — Mojo (LeetGPU #148, hard)

Target: `python3 harness/test_phase2.py mojo differential-attention`
(= `mojo solutions/differential-attention/differential_attention.mojo`,
self-checked against an fp64 host reference). Result: **PASS, 6/6
self-check cases** (statement example, S=1, λ=0, λ=1, V=0 all-zero-O,
moderate 4/32/16).

## Kernel layout

`diffattn_kernel` — thread per (h, i, feature f): each thread folds
mx1/mx2, z1/z2, then computes the FULL-row sumsq of O by walking all
2d features (redundant per thread — the #96/#112 deterministic-
redundancy pattern; O(f) recomputed once more for the normalized
store). Work is O(S·d²) per thread but the self-check shapes stay
small.

## Notes

- All-zero O rows give 0/√(1e-5) = 0 (the spec's all-zeros note).
- fp64 exp/sqrt; device scalars Int32(...).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
differential-attention --skip-cuda` →
`PASS differential-attention (triton:PASS pytorch:PASS mojo:PASS)`.
