# INT8 Quantized MatMul — Mojo transcript (LeetGPU #32)

**Spec**: C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC); int32-exact sum;
round-half-to-even.

## Kernels

- `rowsum_kernel` / `colsum_kernel` — one thread per row/col (launched
  `block_dim=1`), serial int32 sum over K.
- `qmm_kernel` — one thread per output cell, serial MAC over K on raw
  Int8 operands widened to Int32 (int32-exact: |S| ≤ 128·127·2048 <
  2^31), algebraic zero-point correction in the epilogue, fp32 scale,
  hand-written `rint_half_even` (floor + exact-.5 ties-to-even fixup —
  std.math has no rint in 1.2), clamp, Int8 store.

Self-check covers the CUDA spec's statement examples (including the
nonzero-zero-point example 2 and the 5/2 → 2 half-to-even craft),
plus random 17x13x31 (zA=-7,zB=11,zC=3) and 64x96x128 (zA=5,zB=-9,
zC=-2) cases against an int64-exact host reference with the ±1
allowance.

## Bugs hit (fixed in-session)

1. **Pre-pass write race**: the first rowsum/colsum version used 256
   lanes with `i += block_size` strides but wrote ONE Int32 per row —
   all 256 lanes stored, lane 255 (acc=0) won, so the zero-point
   correction never applied (example 2 got 16 instead of 6, corr == S).
2. **Stride mismatch after "fixing" to block_dim=1**: changing the
   launch to one thread per row without changing `i += block_size`
   (256) meant the serial loop only ever touched element 0 (sa=1
   instead of 3 — diagnosed by dumping sa/sb from a minimal kernel).
   Final form: block_dim=1 launch + `for i in range(k)` stride-1 loop.

Also: `Int64(z_a) * z_b * k` needs full Int64 casts (`Int64(z_a*z_b*k)`
computes in Int then widens — safe here since |zA·zB·K| < 2^31), and
`sa[row]` positional getitem is deprecated (works, warns; new code
uses `unsafe_offset`).

## Result

```
example1: 8 9 17 20 ok
example2: 6 ok
half-to-even: 2 ok
case 17x13x31 ok (bad 0)
case 64x96x128 ok (bad 0)
== int8-quantized-matmul: mojo PASS
PASS int8-quantized-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh int8-quantized-matmul`.
