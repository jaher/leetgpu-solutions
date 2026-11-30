# Integral Image — Triton transcript (LeetGPU #77)

**Spec**: summed area table out[i][j] = sum in[0..i][0..j]; reference
is row-scan-then-column-scan in fp32; tolerance scaled with size
(1e-3·max(H,W)·(1+|ref|·1e-6)). Perf H=W=8192 (256 MB).

## Structure

Two passes in the reference's order (fp32, matching arithmetic class):

1. `_rowscan_kernel` — one program per (row, 256-wide chunk); a scalar
   serial scan over the chunk; per-chunk totals stored.
2. Host: exclusive chunk offsets per row (`cumsum(totals) - totals`),
   gathered per column position and added.
3. `_colscan_kernel` — same shape down columns, reading/writing `out`
   in place.
4. Host: column-chunk offsets added.

The serial-scan-in-kernel + host-offset-fold split keeps the
accumulation ORDER identical to the reference within each chunk
(chunks are 256 wide; cross-chunk offsets are exact fp32 adds of chunk
totals). All 7 spec cases pass (3×3 statement example, 1×1, 1×7, 7×1,
5×257, 257×3, 64×64).

## Result

```
== integral-image: triton PASS         (all 7 spec cases)
PASS integral-image (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh integral-image`.
