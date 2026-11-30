# Triton Transcript — Speculative Decoding Verification (LeetGPU #87, medium)

## Goal

Phase-2 Triton port of speculative-decoding token verification: walk
T draft positions per sequence with alpha = min(1, q(t)/p(t)); accept
while u_i < alpha; on first rejection resample from
adj = clamp(q−p, 0) normalized (uniform fallback) via inverse CDF with
r = u[b, T]; all-accepted → bonus from cumsum(target[b, T−1]).
INTEGER output — exact match against the reference (fp32 accumulation
order matters for CDF ties). Perf B=64, T=8, V=32768.

## Design

One program per sequence (grid (B,), 8 warps). The accept/reject chain
is inherently serial per sequence, so the walk is a scalar loop over
T; the V-wide work parallelizes across the program's lanes:

- Rejection total: chunked masked loads + tl.sum of clamp(q−p, 0).
- Inverse CDF: a second chunked pass, running fp32 accumulator acc;
  per chunk tl.cumsum(dv) + acc gives position-wise CDF including
  prior chunks; the first lane with pc/total >= r wins via
  tl.min(where(hit, vv, V)). The res variable carries across chunks
  with a `found` flag (branch arms agree in dtype — res is Int).
- Uniform fallback: ceil(r·V − 1) clamped to [0, V−1] (exact reference
  formula).
- Bonus: same running-CDF pattern over target[b, T−1].

fp32 accumulation order matches the reference's sequential float acc
(critical for exact integer equality on CDF ties).

## Development

### Attempt 1: passed first try

All 13 spec cases pass, including the statement example verbatim
([1, 3, 0, 0]), the accept-all bonus case, the reject-first uniform
fallback, non-power-of-2 vocab V=30, and the 32×8×32768 perf shape.
The chunked running-CDF scan is the serial-scan template from
segmented-prefix-sum (#73).

## Result

PASS all 13 shapes. Files:
solutions/speculative-decoding-verification/triton.py. Verified with
harness/test_phase2.py triton speculative-decoding-verification and
tests/run_exercise.sh speculative-decoding-verification.
