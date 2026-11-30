# FP8 Block-Scaled GEMM — Triton (LeetGPU #140, hard)

Target: `python3 harness/test_phase2.py triton fp8-block-scaled-gemm`
Result: **PASS, all 5 cases** (fp64 torch-verified spec with torch's
native float8_e4m3fn decode as ground truth,
`harness/specs2/fp8-block-scaled-gemm.py`).

## Design

Thread per (m, n): fp64 fold over K in 128-blocks; each block loads
the scale pair once (xs[m, kb], ws[n, kb]) then decodes the 128 fp8
bytes via an inline bit-math helper (`_dec1`, elementwise):

    sign = b >= 128 ? -1 : 1;  e = (b % 128) // 8;  mant = (b % 8)/8
    val = e >= 1 ? 2^(e-7)·(1+mant) : 2^-6·mant

The decode was validated against torch's `float8_e4m3fn` view for all
256 byte values (only 0x7F/0xFF are NaN — excluded by the problem's
finite-payload constraint; the finite set matches exactly).

## Notes

- First draft called the decode on a 2-D block and tripped a
  make_shape_compatible error — decode is elementwise, so decoding
  the (32,) x-row and the (BN, 32) w-block with the same helper works
  once the helper has no shape-dependent internals.
- pow2 via `exp(x·ln2)` (no tl.exp2 needed).
- fp16 store; the statement example (rows 1.0/0.5 × 2.0/−1.0 × 128)
  gives [256, −128], [128, −64] exactly.
