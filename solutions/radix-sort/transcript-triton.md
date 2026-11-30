# Transcript — radix-sort (Triton, GB10 / sm_121)

**Problem (#36, hard):** sort N ≤ 100M uint32 keys ascending,
out-of-place into `output` (perf shape 50M = 200 MB in/out). The
statement MANDATES radix sort. Exact integer match.

## Design

Four 8-bit LSD passes, each pass ONE program — the sorting #15
kernel with float keys swapped for bare integer keys:

- Histogram: (CH,256) one-hot column sum in fp64 (counts < 2^53
  exact), masked lanes zeroed before both passes.
- `tl.cumsum(hist) - hist` gives exclusive digit bases.
- Scatter: `pos = base[digit] + same-digit-before-me` via the
  own-digit column select (mask multiply — the #15 lesson: an
  axis-1 sum counts every earlier lane's digit, and a 2-D
  `tl.gather` blows shared memory), with the running per-digit
  counter carried across chunks. Single program = index-order
  stability per pass, which LSD requires even for bare keys (#36
  CUDA lesson: atomic tickets give arrival order and reorder
  same-digit elements that differ in lower bytes).
- Keys pass through bit-exact as int32-viewed uint32 (shifts/masks
  only — arithmetic on keys never happens, so the int32 view is
  safe); N=1M in ~7 s (single-program trade-off, correctness-first).

## Bugs hit

None — the #15 machinery transferred directly. (The PyTorch variant
hit the conceptual bug for both: see its transcript.)

## Spec harness (`harness/specs2/radix-sort.py`)

Out-of-place exact compare against `torch.sort`; 8 cases mirroring
the CUDA spec: both statement examples, extremes (0 / 0xFFFFFFFF /
0x80000000 / 0x7FFFFFFF), single element, chunk boundary 4097,
random 100k full-range, clustered low-entropy 100k (dup stress),
reduced perf 1M.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh radix-sort --skip-cuda
PASS radix-sort (triton:PASS pytorch:PASS mojo:PASS )
```
