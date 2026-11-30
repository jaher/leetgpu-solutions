# Transcript — sorting (Mojo 1.2.0, max.gpu, GB10)

**Problem (#15, hard):** ascending fp32 sort, in-place, bitwise IEEE
total order. LSD radix over sign-magnitude uint32 keys, the CUDA
#36 three-kernel-per-pass structure rebuilt WITHOUT atomics:

- `count_kernel` — thread t owns the CONTIGUOUS chunk
  `[t*chunk, (t+1)*chunk)`; zeroes its 256-bin hist row (device
  buffers are uninitialized — the #14/`dseen` lesson), then counts.
- `scan_kernel` — thread per digit: `run[t*256+d]` = count of digit-d
  in all earlier chunks; thread 0 serially folds `base[d]` (global
  exclusive digit prefix).
- `scatter_kernel` — thread t walks ITS chunk in increasing index
  order, `pos = base[d] + run[t*256+d] + cnt[t*256+d]++` (private
  counter row, one owner per row → no atomics).

Bit transforms via the pointer-punning idiom
(`f_ptr.unsafe_bitcast[Int32]()` — see below). Host reference: IEEE
keys computed from a frexp decomposition (exact — 23-bit mantissa
fits fp64, denormal exponents clamped to -126 with the mantissa
rescaled), insertion-sorted with UNSIGNED key comparison.

## Bugs hit

1. **Strided thread ownership breaks stability** (the deep one).
   With `i = t; i += T` ownership, same-digit elements are ranked by
   THREAD order, not array order: for T=2 the pass-3 input
   [C0000000@0, C1000000@1, C1100000@2, ...] ranks C1100000 (thread 0)
   before C1000000 (thread 1) although idx 1 < idx 2 — final array
   [1,2,4,5,9,8], 9.0 before 8.0. Hand-traced to certainty. Fix:
   CONTIGUOUS chunks `[t*chunk, (t+1)*chunk)` — then array order =
   (thread order, within-thread order) and `run + cnt` ranks are
   exactly stable. N=1000 went from 985 bad to 0.
2. **Uninitialized `hist` rows**: count only writes bins it sees;
   empty threads' rows stayed garbage and `scan` folded them into
   `run`/`base`, dropping and duplicating keys. Zeroed per-thread
   first.
3. **`float_key` sign algebra**: the negative-float key is
   `0x7FFFFFFF - magnitude_bits` (since `~(mag | 2^31)`), NOT
   `-1 - bits` (which negates an already sign-less magnitude) — and
   the host insertion sort must compare keys as UNSIGNED
   (`UInt32(a) > UInt32(b)`); signed compare sorts positive floats
   (keys ≥ 2^31 = negative int32) first.
4. **Denormal keys**: frexp normalizes denormals to exponents <
   -126, but the IEEE exponent field floors at 0 (biased −126) with
   the value packed into the mantissa; the key formula clamps
   `e = -126` and scales the mantissa by `2^(e+126)` (exact —
   power-of-two).
5. **Mojo 1.2 has NO value-level bitcast**: `reinterpret_as_int32`,
   `.bitcast[Int32]()`, `transmute`, `SIMD.cast(bitcast=True)` all
   fail. The working primitive is POINTER punning:
   `f_ptr.unsafe_bitcast[Int32]()` returns a Pointer[Int32] over the
   same memory (NOT `unsafe_bitcast[Pointer[Int32,...]]`, which
   wraps a pointer-to-pointer — 2 hours burned on that distinction).
6. **`pass` is a reserved keyword** in Mojo (loop variable renamed
   `pnum`).

## Verification

```
$ /tmp/p2env/bin/mojo solutions/sorting/sorting.mojo
case N= 6  kind= 0  ok (bad  0 )
case N= 9  kind= 1  ok (bad  0 )
case N= 64  kind= 2  ok (bad  0 )
case N= 1000  kind= 2  ok (bad  0 )
case N= 1000  kind= 3  ok (bad  0 )
case N= 1000  kind= 4  ok (bad  0 )
sorting mojo: all ok

$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sorting --skip-cuda
PASS sorting (triton:PASS pytorch:PASS mojo:PASS )
```
