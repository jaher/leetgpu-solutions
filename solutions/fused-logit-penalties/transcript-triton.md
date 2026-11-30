# Triton Transcript — Fused Logit Penalties (LeetGPU #121)

## Goal

Phase-2 Triton port of the vLLM/TGI logit-penalty stage: seen[v] =
token in prompt OR generated (−1 = padding), cnt[v] = occurrences in
GENERATED only; z = logits[b,v]; if seen: z = z/r (z>0) else z·r; if
cnt>0: z −= freq·cnt; z −= presence. Order matters (repetition
first). fp32, tol 1e-5 vs fp64 ref. Perf B=8, V=128256, P=1024, G=512.

## Design

Two stages: the token lists (P+G ≤ 1536) are tiny vs V (up to 131k),
so per-request seen masks and generated counts are built host-side
with torch scatter_add (B ≤ 256 list passes), then ONE elementwise
kernel over (B, V) — one program per batch, BV=4096 lanes — applies
the three penalties in order (repetition via two complementary
wheres so positive/negative logits divide/multiply correctly). The
(B, V) sweep is where all the time goes; the list pre-pass is noise.

## Development

### Attempt 1: passed first try

All 6 spec cases pass (statement example exact — negative-logit
multiply, positive divide + both additives, repetition=1.0 no-op;
all-padding; V=33 non-pow2; heavy repeats; 8×4096 realistic-lite).

## Result

PASS all 6 shapes. Files: solutions/fused-logit-penalties/triton.py.
Verified with harness/test_phase2.py triton fused-logit-penalties and
tests/run_exercise.sh fused-logit-penalties.
