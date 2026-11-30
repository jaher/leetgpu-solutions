# Transcript — fp4-matmul (Mojo 1.2.0, max.gpu, GB10)

**Problem (#89, hard):** NVFP4 GEMM, same contract. Thread per
(m, n) output cell, K streamed in 16-blocks: per block decode the
row's 8 packed bytes (nibble parity selects high/low), decode both
E4M3 scales, fp64-accumulate. Output via the NATIVE Float16 type
(`Pointer[Float16]` + `DType.float16` buffers + `Float16(acc)`
— the fp16-batched-matmul #37 pattern; a manual bit-level
round-to-nearest-even helper was drafted first and thrown away).

## Bugs hit

1. **Int/Int32 boundary soup** — the nibble ternary `(px >> 4) & 15
   if k % 2 == 0 else px & 15` produces Int; helper functions
   initially typed Int32 fought every call site. Fix: type the
   helpers' parameters `Int` (host buffers index in Int) and let
   the ternary stay Int.
2. **`Float32.bitcast[Int32]` doesn't exist** — moot after
   switching to the native Float16 path.

## Verification

```
$ /tmp/p2env/bin/mojo solutions/fp4-matmul/fp4_matmul.mojo
case M= 2  N= 2  K= 16  a= 1.0  kind= 0  ok (bad  0 )
case M= 3  N= 5  K= 32  a= 1.0  kind= 1  ok (bad  0 )
case M= 30  N= 50  K= 64  a= 0.125  kind= 1  ok (bad  0 )
case M= 128  N= 128  K= 256  a= -2.0  kind= 1  ok (bad  0 )
case M= 64  N= 64  K= 128  a= 0.015625  kind= 1  ok (bad  0 )
fp4-matmul mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh fp4-matmul --skip-cuda
PASS fp4-matmul (triton:PASS pytorch:PASS mojo:PASS )
```
