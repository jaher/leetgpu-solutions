# row-argmax — Modular Mojo transcript

## Goal

LeetGPU #126 (medium), phase 2, Mojo path: row-wise argmax with
lowest-index ties on the GB10 via a Mojo GPU kernel (Mojo 1.2.0,
max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One block per row: 256 lanes stride over V, each tracking (local max,
first local index) into max/idx slots; the HOST folds 256 pairs per
row. Parallel-lane structure (vs the Triton kernel's sequential chunks).

## Development

**The tie bug the parallel structure creates**: with lanes striding
(lane L covers L, L+256, L+512, ...), the FIRST OCCURRENCE of the max
is not necessarily in the earliest lane — lane 231's occurrence at
column 999 beat lane 236's at column 748 under a strict-greater fold
(row 5 of the tie case: got 999, want 748). Lane order equals
first-column order, but later occurrences within a lane's stride break
the correspondence. Fix: the fold compares (max, idx) pairs — higher
max wins; on EQUAL max, the SMALLER index wins. The Triton kernel is
immune (sequential chunks are visited in column order).

## Verification

`python3 harness/test_phase2.py mojo row-argmax` → PASS (2 cases: the
statement's 2×4 example → [1, 1] exact; 7×1000 random with a tie forced
at column V−1 in every row — 0 mismatches after the fold fix).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.53 ms at B=256, V=128k, 249 GB/s).

## Teaching pass

- Parallel-lane argmax folds need an INDEX tiebreak, not just
  strict-greater — the lane that SEES the max first is not the lane
  holding the lowest-column occurrence.
- The injected-tie test (max value copied to column V−1) is what
  exposed it: a random payload almost never produces exact fp32 ties.
- UInt32 index slots with a 0x7FFFFFFF "no occurrence" sentinel handle
  the empty-lane case in the fold.
