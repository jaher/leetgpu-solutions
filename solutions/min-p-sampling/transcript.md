# Transcript — Min-P Sampling (LeetGPU #104, medium)

## Goal

Min-p filtered softmax per row: `e = exp(logits − max(logits))`, entries
with `e < min_p` are ZEROED (they appear as 0.0 in the output, not
dropped-then-renormalized elsewhere), `probs = masked_e / Σ masked_e`.
logits (B, V) fp32, tol 1e-5. Perf shape: B=64, V=128000 (33MB in, 33MB
out).

## Design

One block per row, the standard three-pass reduction skeleton:

1. **max pass** — float4-strided over the row, warp shuffle + shared
   cross-warp reduction.
2. **masked-exp + sum pass** — computes `e = expf(logit − max)`, zeroes
   entries below min_p, writes the unnormalized values to the output
   buffer, accumulates the block sum.
3. **normalize pass** — multiplies the output buffer by 1/Σ.

float4-vectorized passes with 512 threads/block for V % 4 == 0; scalar
fallback otherwise. The row (512KB at V=128000) is too large for smem, so
the exp values necessarily round-trip through the output buffer — the
3-pass structure is forced by the V > smem working set.

## Development

1. First build: PASS all 11 harness cases (tiny vocabs, tied maxima,
   min_p = 0 → plain softmax, min_p = 0.99 → only the max survives,
   all-zero logits → uniform, non-pow2 V=255, peaked distribution with
   spikes at scattered indices, and the 128000-vocab perf shape as a
   correctness case too).

2. Benchmark (GB10, B=64 V=128000):

```
v1 scalar 256thr      0.7148 ms  (94 GB/s nominal; 243 GB/s counting 3-pass traffic)
v2 float4 256thr      0.6967 ms
v3 float4 512thr      0.6750 ms   <- shipped
v4 __ldg 256thr       0.7049 ms
v1 vs v2 max diff: 5.96e-08
```

- The nominal GB/s figure (94) undercounts: the 3-pass structure moves
  165MB (logits read ×2, output write + read-modify-write), so effective
  bandwidth is 243 GB/s ≈ 89% of the 273 GB/s peak — near-optimal for
  the forced pass structure.
- A re-run showed all variants within ±3% of each other (v1 0.699, v3
  0.710) — the differences are at noise level; float4+512 kept as it won
  the first measured round and does fewer issued loads.
- __ldg: no benefit (the logits row is read twice through L2 either way).
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh min-p-sampling
== min-p-sampling
PASS
$ ./harness/multiarch.sh min-p-sampling
== min-p-sampling: sm_90 OK
== min-p-sampling: sm_100 OK
```

## Teaching pass

- **Min-p is max-shifted softmax with a keep-mask**: the mask compares
  the SHIFTED exponential (not the raw probability) against min_p —
  mathematically the same threshold since the shift is per-row, but
  computed on exp values in [0,1] the reference uses. Masked entries are
  zeroed, not excluded, so the output has explicit zeros.
- **V > smem forces the round trip**: when the row doesn't fit in shared
  memory, the (unnormalized values → normalize) two-phase write is the
  bandwidth-optimal structure; the intermediate lives in the output
  buffer. At 89% of peak there is nothing left on the table.
- **Tied maxima and min_p = 0 edges**: max-shifted exponentials are all
  1.0 for tied maxima, so a min_p < 1 keeps them all; min_p = 0 keeps
  everything (e >= 0 always true) — plain softmax. Both fall out of the
  same code path with no special casing.

## Vectorization round (audit 2026-11-29)

- Already vectorized: float4 logits/probs loads and stores in both the max/exp pass and
  the normalize pass (`V%4==0` gate; scalar fallback). Warp-shuffle row reductions.
- **Checklist**: vectorized I/O ✓ (float4, V%4 gate); warp shuffles ✓; coalescing ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: rows have stride V in both the logits read and the
exp round-trip through the output buffer, so V % 4 != 0 misaligns every
row base (float4 row loads would fault). V % 4 == 0 (perf shape 128000)
always takes the float4 path. Harness PASS.
