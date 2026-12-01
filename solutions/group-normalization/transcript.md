# Transcript — Group Normalization (LeetGPU #105, medium)

## Goal

Group normalization matching `F.group_norm`: per (n, g) group of C/G
consecutive channels, statistics over (C/G, H, W) with **biased** variance
(1/count), `Y = gamma·(X−mean)/sqrt(var+eps) + beta`. X/Y (N,C,H,W),
gamma/beta (C). tol 1e-4. Perf shape: N=8, C=512, H=W=64, G=32 (group =
65536 elements, X = 67MB).

## Design

One block per (n, g); two traversals of the group's data:

1. **Stats pass**: float4-strided, accumulating both Σx and Σx² in one
   traversal (biased variance = E[x²] − E[x]²), warp-shuffle + shared
   block reduction for both values at once; `rsqrtf(var + eps)`.
2. **Normalize pass**: re-reads X, applies the per-channel gamma/beta
   (channel derived from the element index: `c0 + i/HW`).

float4 only when H·W % 4 == 0 — a vector then never spans a channel
boundary (gamma/beta would be wrong) and the group base stays 16-byte
aligned. Scalar fallback otherwise.

## Development

1. First version assumed gsize % 4 == 0 always and cast X+base to
   float4 unconditionally → **CUDA error: misaligned address** on the
   non-pow2 case (C=12, G=4 → cg=3, H=W=7 → gsize=147, not 4-aligned).
   Second latent bug in the same cast: with H·W % 4 != 0 a float4 spans
   two channels → wrong gamma/beta. Fixed with the `HW % 4 == 0` gate +
   scalar tail loop. PASS all 10 cases.

2. Benchmark (GB10, N=8 C=512 H=W=64 G=32):

```
v1 scalar 256thr               0.9849 ms  (204 GB/s eff)
v2 float4 256thr               0.9123 ms  (221 GB/s eff)
v3 float4 512thr (shipped)     0.8839 ms  (228 GB/s eff)
v1 vs v2 max diff: 4.77e-07
```

- Traffic: X read ×2 (stats + normalize) + Y write = 201MB; 228 GB/s =
  84% of the 273 GB/s peak.
- 512 threads beats 256 by 4% (more latency hiding on the strided
  traversal).
- Welford single-pass variance: not applicable — the normalize pass must
  re-read X regardless (group data > smem), so a second traversal is
  already required; sum/sumsq in one pass beats two Welford passes.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh group-normalization
== group-normalization
PASS
$ ./harness/multiarch.sh group-normalization
== group-normalization: sm_90 OK
== group-normalization: sm_100 OK
```

Harness cases: the upstream list — example shape, G=1 (layernorm-like),
G=C (instancenorm-like), all-zeros, negatives with nontrivial gamma/beta,
non-pow2 (C=12 G=4, H=W=7), mid 32×16×16, large 64×32×32, non-square
spatial (8×32), and the perf shape as a correctness case.

## Teaching pass

- **Group norm = per-group mean/variance + affine**: G=1 degenerates to
  layer norm, G=C to instance norm — one kernel covers the whole family.
- **Biased variance**: torch uses 1/count (not 1/(count−1)); computing
  E[x²] − E[x]² in one traversal matches it and halves the stats work
  vs. Welford here (Welford's numerical stability matters when mean ≫
  std; with eps and 1e-4 tolerance on unit-scale data, sum/sumsq is
  fine — and the harness's ±3-range inputs confirm it).
- **Vectorization must respect reduction-group boundaries**: a float4
  spanning two channels silently applies the wrong gamma/beta — gate on
  H·W % 4, not just gsize % 4, and let the misaligned-base case fall to
  the scalar path (the "misaligned address" error only shows at runtime).
- **One traversal for two statistics**: Σx and Σx² share the same loads;
  reducing both through the same shuffle/shared structure costs nothing
  extra.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Pass 1 (sum/sumsq) widened: the sum is order-independent, so its float4
bulk now covers gsize/4*4 elements whenever the group base is 16B-aligned
(gsize % 4 == 0) — a strict superset of the old HW % 4 == 0 gate (e.g.
HW=9, cg=4 -> gsize=36 vectorizes now); the <4-element remainder stays
scalar in the same kernel. Pass 2 keeps the channel-safety gate (HW % 4 ==
0 — vectors must never span a channel), and its scalar remainder loop was
fixed to cover the WHOLE group when vectors are channel-unsafe (previously
it keyed off pass 1's n4 and would compute nothing for the new
ragged-HW/even-gsize case — caught by a targeted host check, worst err
5.1e-07 on N=2 C=8 H=W=3 G=2).

Bench (perf shape N=8, C=512, H=W=64, G=32 — HW%4==0, unchanged path):
v3 shipped 0.905 ms (222 GB/s eff), as before. Harness PASS. bench.cu
unchanged.
