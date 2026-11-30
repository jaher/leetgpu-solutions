# Integral Image — Mojo transcript (LeetGPU #77)

**Spec**: summed area table; row-then-column fp32 reference; size-
scaled tolerance.

## Kernels

- `rowscan_kernel` / `colscan_kernel` — one program per (row, chunk) /
  (column, chunk), thread 0 serial fp32 scan over the 256-wide chunk,
  per-chunk totals; host folds exclusive chunk offsets and applies
  them host-side (per-chunk scalar adds — the same arithmetic the GPU
  path would do, kept on the host for the self-check).

## Bugs hit (fixed in-session)

1. **Grid-axis swap**: kernels read the row from `block_idx.x` but the
   launches put the row dimension on grid Y — every block processed
   row 0 and rows 1+ were never written (3×3 case: got[3..8] wrong/0).
   Fix: grid `(h, ncw)` for rowscan / `(w, nch)` for colscan to match
   the kernel's axis usage.
2. `ref` is reserved in Mojo 1.2 (third occurrence — #33, #44) —
   renamed `refb`.
3. `var tol = 1e-3 * mx` (Int rhs) tripped a pass-manager "SIMD type
   must be floating point" constraint at instantiation — typed
   explicitly: `var tol: Float64 = 1e-3 * Float64(mx)`.
4. The case print said "ok" unconditionally — now branches on `bad`.

## Result

```
case 3x3 ok (bad 0)
case 1x1 ok (bad 0)
case 1x7 ok (bad 0)
case 7x1 ok (bad 0)
case 5x257 ok (bad 0)
case 257x3 ok (bad 0)
case 64x64 ok (bad 0)
== integral-image: mojo PASS
PASS integral-image (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh integral-image`.
