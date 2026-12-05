# Transcript — ViT Patch Embedding (LeetGPU #118, medium)

## Goal

ViT patch embedding: extract non-overlapping P×P patches as
(B, N, C·P·P) tokens (N = (H/P)·(W/P)), project with W (D, C·P·P) plus
bias, prepend the CLS token row, and add pos_embed (N+1, D). images
(B, C, H, W). tol 1e-4. Perf shape: B=64, C=3, H=W=224, P=16, D=768
(ViT-B/16: N=196, K=768 → 14.7 GFLOP GEMM).

## Design

Three kernels:

1. **extract**: one thread per output element of the (B·N, K) patch
   buffer; index decomposition `k = c·P² + ph·P + pw`,
   `n → (phh, pww)`, source `images[b, c, phh·P+ph, pww·P+pw]` — the
   permute in pure indexing, coalesced because consecutive threads vary
   pw (consecutive image columns within a patch row).
2. **GEMM + bias**: the register-blocked 64×64/4×4 kernel computing
   `tokens = patches · W^T` (W accessed transposed via `Wt[c2·K + r2]`)
   with the bias folded into the epilogue.
3. **finalize**: adds pos_embed, writing the CLS row (token 0) from
   cls_token and rows 1..N from tokens + pos[1..N].

## Development

1. **FAIL 1 (in-place GEMM race)**: the first version wrote the GEMM
   result back over the patches buffer (Cbuf = A). Blocks sharing a row
   tile but different column tiles overwrite A[k] values other blocks
   still need — mismatch on the (8,3,224,224,16,192) case
   (`got 2.93, want −0.0065`). Fixed by giving the GEMM a separate
   tokens buffer.

2. PASS all 11 harness cases afterwards (tiny 2×2, 4×4 shapes, constant
   fills, non-pow2 P=5 with 30×30, non-square 18×24, 224×224 at D=192
   and the ViT-B/16 perf shape).

3. Benchmark (GB10, B=64 C=3 224×224 P=16 D=768):

```
v1 extract + gemm + finalize (shipped)   3.0680 ms
v2 fused-extract gemm + finalize         3.9265 ms   (extract fused into A-staging)
v1 vs v2 max diff: 0
```

- Fusing the patch gather into the GEMM's A staging is 25% SLOWER: the
  per-element index math inside the k-loop defeats the cheap coalesced
  pre-extraction; the separate patches buffer (29MB, L2-resident) is
  read by every k-tile from fast memory instead.
- GEMM portion ≈ 2.7 ms → ~5.4 TFLOPS on the 14.7 GFLOP contraction.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Teaching pass

- **Patch extraction is a permute, not a convolution**: with P·P patches
  the "kernel" is the identity over each patch — the whole op reduces to
  index arithmetic into a contiguous (B·N, C·P·P) buffer that a GEMM then
  consumes. Getting the row-major k ordering (c outer, ph, pw inner) to
  match W's layout is the only subtlety.
- **Never write a GEMM in place over its A input**: tiles of A are
  re-read across column-tile blocks; overwriting A with C races with
  those reads. The failure only shows on shapes with multiple column
  tiles (D=192 > TILE=64 here) — the small cases pass by luck.
- **Materializing an im2col buffer beats gathering inside the GEMM** when
  the buffer fits comfortably in L2 (29MB here): the GEMM's staging loop
  stays dumb and fast, and the extraction runs as a bandwidth-bound
  coalesced pass.
- **CLS + positional embedding as a final elementwise pass**: token 0 is
  the class token, tokens 1..N are the patches; one pass adds pos[n]
  with the offset handled by an index shift.

## Vectorization round — evaluated (audit 2026-11-29)

- Patch-extraction GEMM (im2col-flavored loader + regblock core): the loader gathers
  16x16 patches (strided reads by design — the im2col pattern from M25); the GEMM core
  already has smem tiles + register blocking. float4 applies to the contiguous weight
  staging; the patch-gather side is inherently strided. Evaluated: second-order at the
  D=192 perf shape (launch-bound).
- **Checklist**: vectorized I/O — evaluated (weights only; patch-gather strided) ✓;
  regblock ✓; separate-tokens buffer ✓ (in-place race fix from the original session).

## Efficiency sweep round 10 (2026-12-05)

Shipped solve() probed directly: baseline **0.7339 ms** (bench.cu
carries its own variant copies measuring 2.82/3.41 for different
pipelines). Pathology: two per-call `cudaMalloc`/`cudaFree` pairs
(patches + tokens). Fixed with the cached-workspace pattern. Re-probe:
**0.1919 ms (3.8x)**. CUDA harness bar PASS.
