# PyTorch Transcript — Parallel Reverse Scan / GAE (LeetGPU #110)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): vectorized delta +
division-free reverse doubling scan.

## Design

delta vectorized with a shifted next-value tensor (zero bootstrap
row), then a RIGHT-to-left doubling scan over the associative pair op
(d1,c1)⊕(d2,c2) = (d1 + c1·d2, c1·c2): at step off, every position
t < S−off absorbs the window to its right — d[:, :S−off] +=
cc[:, :S−off]·d[:, off:]; cc[:, :S−off] *= cc[:, off:]. log2(S)
tensor steps, no sequential loop, no division.

## Development

### Attempt 1: slice direction inverted

The first draft updated positions t ≥ off with partners at t − off —
the FORWARD-scan slicing applied to a reverse recurrence. The
doubling for the reverse direction must update LEFT positions from
RIGHT partners (positions with no right partner keep their window).
Symptom: wrong from the very first doubling step on every case with
S > 2. Fixed by flipping both slice pairs.

### Attempt 2: PASS

All 14 spec cases pass; the statement example [3.308, 4.24, 4.2, 2.0]
is exact.

## Result

PASS all 14 shapes. Files: solutions/gae-reverse-scan/pytorch.py.
Verified with harness/test_phase2.py pytorch gae-reverse-scan.
