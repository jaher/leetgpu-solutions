# Triton Transcript — INT4 Weight-Only Quantized MatMul (LeetGPU #81, medium)

## Goal

Phase-2 Triton port of W4A16 GEMM: y (M,N) fp16 = x (M,K) fp16 @
dequant(w_q, scales)ᵀ. w_q (N, K/2) uint8, HIGH nibble = even k,
LOW = odd k, value = nibble−8 ∈ [−8,7]; group scale scales[n, k//G].
CUDA-harness tolerances: atol=0.05, rtol=0.01 (fp16 out). Perf
4096³ G=128.

## Design

One program per (BM×BN) y-tile, K streamed in BK chunks. Per chunk:

- Load x-tile (BM, BK) fp16.
- Load the K/2 packed bytes (BN, BK/2), unpack with
  `(wq >> 4) & 0xF` / `wq & 0xF`, `tl.join(hi, lo)` then
  `tl.reshape(w4, (BN, BK))` restores k order (join puts the pair on a
  new trailing axis — exactly the high-even/low-odd layout).
- Dequant: gather group scales with `grp = (k0 + arange(BK)) // G`
  (works because BK ≤ G·ceil — group index is per-k, and G ≥ 2 always
  divides the k range cleanly at BK=64 for G ∈ {2,4,8,...} only when
  BK is a multiple of G... in practice the per-k gather makes no
  alignment assumption).
- `tl.dot(xv, tl.trans(wt), acc, input_precision="ieee")` — the tf32
  default is fine for atol=0.05 here, but ieee costs nothing at these
  sizes and keeps one convention across all phase-2 GEMMs.

## Development

### Attempt 1: passed first try

All 7 spec shapes passed on the first run, including G=128 == K
(one scale per row) and the 1×1×4 G=2 minimal case. The nibble
interleave via `tl.join` + `reshape` was the only new construct vs
prior GEMM solutions (matrix-multiplication #6, fp16-batched-matmul).

## Result

PASS all 7 shapes. Files: solutions/int4-matmul/triton.py. Verified
with harness/test_phase2.py triton int4-matmul and
tests/run_exercise.sh int4-matmul.
