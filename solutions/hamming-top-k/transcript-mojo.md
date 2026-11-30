# Hamming Top-K Search — Mojo (LeetGPU #122, medium)

Target: `python3 harness/test_phase2.py mojo hamming-top-k`
(= `mojo solutions/hamming-top-k/hamming_top_k.mojo`, self-checked
against a host reference). Result: **PASS, 6/6 self-check cases**
(both statement examples, N=1, identical codes, extremes, random
N=64).

## Kernel layout

- `dist_kernel` — thread per code: SWAR popcount over the 8-word XOR
  (values masked `& 0xFFFFFFFF` after Int64 widen).
- `select_kernel2` — single thread: 257-bin histogram + prefix bases
  + stable index-order placement (hist/base buffers passed in as
  device buffers — device scratch allocation doesn't exist on this
  driver path).

## Bugs found and fixed

- **Host reference sign-extension**: the host popcount XORed
  `Int64(hq[w]) ^ Int64(hcd[...])` without the 32-bit mask — Int64()
  sign-extends, so negative words contributed up to 32 extra high
  bits (dist came out 333 > 256). The device kernel had the mask;
  only the reference was wrong. Fixed by masking both operands.
- `out` as a parameter name → compile error (the reserved-word list
  grows: out, ref, pass, …) → renamed `oarr`.
- `Int64(kk)` casts for Int64/Int compares.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
hamming-top-k --skip-cuda` →
`PASS hamming-top-k (triton:PASS pytorch:PASS mojo:PASS)`.
