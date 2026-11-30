# Transcript — sorting (Triton, GB10 / sm_121)

**Problem (#15, hard):** sort N ≤ 1M fp32 ascending, IN-PLACE
(sorted result back into `data`). The CUDA harness compares EXACTLY
under IEEE total order (bitwise, via the sign-magnitude uint32
transform), which is stricter than value order: -0.0 must precede
+0.0, so a value-space `torch.sort` reference is insufficient.

## Design

LSD radix sort, four 8-bit digit passes over the sign-magnitude
uint32 keys (the #36/#15 CUDA design):

1. `_f2u_kernel` — fp32 → sortable uint32: negatives `~bits`,
   positives `bits | 2^31`. Exact IEEE total order, -0.0 (key
   0x7FFFFFFF) before +0.0 (key 0x80000000).
2. `_radix_pass_kernel` — ONE program (grid `(1,)`) per pass: stream
   N keys in CH=1024 chunks, build the 256-bin histogram as a
   (CH,256) one-hot column sum in fp64, `tl.cumsum` → exclusive
   digit bases, then re-stream scattering each key to
   `pos = base[digit] + same-digit-before-me` with the running
   counter `cnt` carried across chunks. A single program gives
   trivially stable index order — REQUIRED per pass (the #36 lesson:
   atomic tickets = arrival order = corrupt lower-byte order).
3. `_u2f_kernel` — invert the transform.

The single-program choice trades speed for correctness-first: Triton
on this build has no reliable stable inter-program scatter (atomics
give arrival order; tl.gather is untrustworthy at multi-warp widths
— the #110 lesson), and the CUDA-style hist/scan/scatter split needs
a stable intra-chunk rank this build can't produce. N=1M sorts in
~7 s on the GB10 — slow but exact, and the phase-2 bar is
correctness.

## Bugs hit

1. **`tl.sum(precnt, axis=1)` sums ALL digit columns** — for each
   lane that counts every earlier lane's digit (i.e. the lane index
   in disguise), not the same-digit-before count. Selecting the OWN
   digit column needs an elementwise multiply by the
   `(digit == my-digit)` mask; a 2-D `tl.gather` with a (CH,1) index
   broadcasts to a CH×256 fp64 register tensor and blows the 101 KB
   shared-memory limit.
2. **Masked-lane pollution**: `other=0` loads give phantom digit-0
   lanes — 1018 phantom keys in a 6-element chunk inflated the
   histogram and pushed real keys out of place. One-hot zeroed with
   `tl.where(mm[:, None], onehot, 0.0)` BEFORE both histogram and
   scatter accounting.
3. **Scalar 2^31 / 2^32−1 literals overflow int32** ("Scalar
   2147483648 is out of range for type int32") — keys split into
   high bit + low-31-bits with 2147483647-max arithmetic.
4. **`(u >> 31) == 1` fails for negative int32** — Triton's `>>` on
   int32 is ARITHMETIC (sign-extending): negative keys give `-1`,
   not 1, so the branch test never fired and the inverse transform
   emitted NaN. Fix: test `!= 0` (or load through a uint32 view).
   The f2u direction escaped because that kernel casts to
   `tl.uint32` BEFORE shifting.

## Spec harness (`harness/specs2/sorting.py`)

Mirrors the CUDA spec exactly: statement example, ±0.0 ordering,
negatives across magnitudes, single element, sorted/reverse/
all-equal, random 100k, denormals (1e-38/1e-45), perf N=1M. `check()`
compares in KEY space (transform → sort keys → equal), asserting the
bitwise IEEE total order rather than value order.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sorting --skip-cuda
PASS sorting (triton:PASS pytorch:PASS mojo:PASS )
```
