# Transcript — Token Embedding Layer (LeetGPU #106, medium)

## Goal

`out[b,t,:] = LayerNorm(token_embeddings[token_ids[b,t]] +
position_embeddings[position_ids[t]]) · gamma + beta` — embedding lookup +
add + layer norm (biased variance, eps inside rsqrt). token_ids (B,T) /
position_ids (T) int32; token_embeddings (V,D), position_embeddings (P,D).
tol 1e-4. Perf shape: B=32, T=512, V=30000, P=2048, D=768 (16384 rows).

## Design

One block per (b, t) row:

- Look up both embedding rows (gather via the int ids) and add them into
  a shared-memory staging buffer (D=768 → 3KB), coalesced across threads.
- Layer norm entirely in registers/smem: single-traversal Σx + Σx²,
  warp-shuffle + shared block reduction, biased variance
  `E[x²] − E[x]²`, `rsqrtf(var + eps)`, then the gamma/beta affine —
  writing straight from the smem copy (no re-read of the embeddings).

## Development

1. First build: PASS all 7 harness cases (handmade example and
   single-token case; random (8,64,V=256), (3,17,V=100), (5,100,V=1000),
   (4,128,V=2048), and the perf shape (32,512,V=30000) as a correctness
   case).

2. Benchmark (GB10, B=32 T=512 D=768):

```
v1 block-per-row 256thr (shipped)   0.4383 ms
v2 512thr                           0.4623 ms
v3 float4 staging + affine          0.4604 ms
v1 vs v3 max diff: 1.19e-06
```

- 256 threads wins over 512 (more blocks resident: 16384 blocks of 3KB
  smem — occupancy is block-limited, and 512 threads halves resident
  blocks).
- float4 staging: no measurable gain — the gathers (two random-ish rows
  per block) dominate the memory phase, not the staged add/normalize.
- Effective traffic ≈ 50MB gathered embeddings + 50MB output in 0.44 ms
  ≈ 227 GB/s — 83% of peak.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Teaching pass

- **Embedding + LN is a gather plus a per-row reduction**: the row
  (D=768) fits comfortably in smem, so the standard fused pattern —
  stage once, reduce in registers, affine from smem — avoids re-reading
  the embeddings entirely (a no-smem version would gather twice).
- **Gather locality dominates**: token ids are random over a 30000-row
  table, but only 16384 of 30000 rows are touched — the 50MB working set
  plus output fits the L2 window, which is why the kernel runs at 83% of
  DRAM peak despite the random access.
- **256 vs 512 threads at fixed work**: when occupancy is block-limited
  (one row = one block, many blocks), bigger blocks reduce resident
  blocks and lose; the winner here is the smaller block.

## Vectorization round (audit 2026-11-29)

- **Gather stage**: `sx[d] = te[d] + pe[d]` now uses float4 loads/stores when
  `D % 4 == 0` (token/position row bases are D*4B-aligned; D=768 perf shape);
  scalar fallback. The smem staging buffer (extern shared) is 16B-aligned by default.
- **Checklist**: vectorized I/O ✓ (float4 gather, D%4 gate); smem staging ✓ (pre-existing);
  warp-shuffle LayerNorm reductions ✓ (pre-existing); coalescing ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated; the kernel ALREADY follows the 2-D+ rule — f4_mode is tested
per-row inside the launch (no whole-problem branch). For D % 4 != 0 the
embedding row bases tok*D / pos*D are misaligned, so the scalar row loop
is the only legal path (alignment fallback, not a downgrade; perf shape
D=768 always float4). Rationale recorded in source. Harness PASS.
