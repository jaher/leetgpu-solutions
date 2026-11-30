# Transcript — fp4-matmul (Triton, GB10 / sm_121)

**Problem (#89, hard):** NVFP4 GEMM — y(fp16) = alpha ·
(dec(x_q)·xscale) @ (dec(w_q)·wscale)ᵀ. FP4 E2M1 nibble table
{0, .5, 1, 1.5, 2, 3, 4, 6}±, high nibble = even k / low = odd k,
per-16 blocks with E4M3 (fp8, bias-7 exponent) scales as raw uint8.
Tolerance 0.1 + 5e-2 rel. Perf M=2048 N=18432 K=3072.

## Design

Dequantize-then-GEMM in ONE kernel: each (32, 32) output tile
streams K in BK=64 chunks; per chunk it

1. loads BK/2 packed bytes per row, unpacks nibbles (high = even k,
   low = odd k) and decodes FP4 via nested `tl.where` chains on the
   VALUE bits (sign masked first!), sign applied after;
2. loads the chunk's BK/16 E4M3 scale bytes per row, decodes
   (sign · (1 + man/8) · 2^(exp−7), subnormal branch for exp=0);
3. expands the scales 16× along k via
   `reshape(broadcast_to(scale[:, :, None], (BM, BK//16, 16)),
   (BM, BK))`;
4. fp32 `tl.dot` (ieee) of the dequantized tiles.

Alpha at the store; output fp16. E4M3/FP4 values are exact in
fp32, so the dot is exact per product; only accumulation order
differs from the fp64 reference — far inside 0.1 + 5e-2 rel.

## Bugs hit

1. **Sign bit not masked before the value decode** — nibbles ≥ 8
   fell through the `== 1..7` chain to 0.0, then negated to −0.0:
   w row 1 (0xAA bytes = −1.0) decoded to zero and the statement
   example returned 0 instead of −16. Fix: `nib & 7` for the value
   lookup, sign from `nib >= 8`.
2. **Missing byte-column masks when BK > K** — with K=16 and BK=64,
   the byte loads read 32 bytes from an 8-byte row (OOB garbage):
   got 24.0 instead of 32.0 on the first cell. Masked with
   `bcols < K//2` (and `sidx < K//16` for the scales).

## Spec harness (`harness/specs2/fp4-matmul.py`)

fp64 reference (nibble interleave via strided assignment, E4M3
decode, `repeat_interleave` scale expansion, one GEMM), 8 cases
mirroring the CUDA spec: statement example (32/−16/16/−8 verified),
zero-x, tiny 2-block, odd mn, negative alpha, 255×100, moderate,
reduced perf. Scale generator mirrors the CUDA fill_scales
(bias-7 encoding — the raw-exponent bug documented there).

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fp4-matmul --skip-cuda
PASS fp4-matmul (triton:PASS pytorch:PASS mojo:PASS )
```
