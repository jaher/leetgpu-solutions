# Transcript — Layer Normalization (LeetGPU #113, medium)

## Goal

Per row of (N, C): biased-variance layer norm with affine —
`Y = w·(x − mean)/sqrt(var + eps) + b`. fp32, tol 1e-4. Perf shape:
N=65536, C=512 (134MB in + 134MB out).

## Design

Block per row; the row (2KB) staged in shared memory once:

- float4 staging when C % 4 == 0; single-traversal Σx + Σx² in registers,
  warp-shuffle + shared block reduction for both statistics.
- Biased variance `E[x²] − E[x]²`, `rsqrtf(var + eps)`, then the
  weight/bias affine written straight from the smem copy (float4 stores).
- Scalar fallback kernel for C % 4 != 0 (the C=1, C=2 test cases).

## Development

1. First build: PASS all 8 harness cases (handmade 1×1, 2×2, 2×4, 4×4;
   random 8×16, 4×4096, 128×256; perf shape 65536×512 as a correctness
   case).

2. Benchmark (GB10, N=65536 C=512):

```
v1 smem 256thr (scalar io)    1.1663 ms  (230 GB/s)
v2 smem 512thr                1.2513 ms  (215 GB/s)
v3 no-smem (re-read input)    1.1910 ms  (225 GB/s)
v4 float4 256thr (shipped)    1.1576 ms  (232 GB/s)
v1 vs v4 max diff: 1.43e-06
```

- float4 edges out scalar by 3% (231-232 GB/s effective — 85% of the
  273 GB/s peak counting one input read + one output write).
- 512 threads is 7% slower (more blocks resident at 256 wins for
  block-per-row workloads, same as the token-embedding finding).
- The no-smem variant (re-reading input in the normalize pass) is only
  2% slower — L2 absorbs the second read at this working-set size; the
  smem copy still wins slightly by eliminating it.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Teaching pass

- **Layernorm is the fused-reduction template**: stage the row once,
  reduce two statistics in one traversal, apply the affine from on-chip
  data. Everything else (gather, embedding add, per-channel scale) is a
  variation on this skeleton — the token-embedding and group-norm
  solutions reuse it verbatim.
- **Biased variance in one pass**: E[x²] − E[x]² matches torch's
  `unbiased=False` semantics; two Welford passes would double the reads
  for no accuracy benefit at these scales.
- **float4 pays even on "simple" streaming**: 3% here; the affine phase
  reads w/b per element either way, so the win is purely in the
  stage/store phases.
- **C=1 edge**: variance is 0, so the output is bias-only (x−mean = 0);
  eps keeps rsqrtf finite — the 1×1 case exercises exactly this.

## Vectorization round (audit 2026-11-29)

- Already vectorized: float4 row loads/stores (`D%4==0` gate — row bases 16B-aligned),
  warp-shuffle mean/var reductions, rsqrtf. Scalar fallback for ragged D.
- **Checklist**: vectorized I/O ✓ (float4, D%4 gate); warp shuffles ✓; rsqrtf ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: rows have stride C, so C % 4 != 0 misaligns every
row base (float4 row loads would fault). C % 4 == 0 (perf shape 512)
always takes the float4 staging path. Harness PASS.
