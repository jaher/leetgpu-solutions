# relu — Modular Mojo transcript

## Goal

LeetGPU #21 (easy), phase 2, Mojo path: `out = max(0, x)` fp32 on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-element with a branchless-feeling branch (`if v < 0: v =
0`) — the compiler predicates it. Block 256 (vector-addition's choice;
the reverse-array sweep showed 256 ≥ 512/1024).

## Development

One Mojo 1.2 discovery this round: **heterogeneous-length comptime lists
can't be array elements** — `comptime cases = [[-2.0,...5 elems],
[2.0]]` fails because `Array[Float64, 5]` ≠ `Array[Float64, 1]` (and the
tuple variant fails the same way). Unrolled the fixed cases into inline
blocks with per-element assignment; the large random case stays a normal
runtime loop. No kernel changes needed.

## Verification

`python3 harness/test_phase2.py mojo relu` → PASS (3 cases: the
statement's [-2,-1,0,1,2], boundary magnitudes [1e-6,1e6] signs, and an
odd-size 1,000,003 random payload — worst 0.0 exact).

## Benchmarks (GB10, sm_121; N=25M equivalent pattern, host clock)

The .mojo binary self-verifies only (no bench loop in the checked-in
kernel); the Triton/pytorch measurements above cover the pattern: a
2-tensor elementwise op at 234–236 GB/s DRAM peak. The Mojo kernel is
the same one-thread-per-element structure as vector-addition's
(231 GB/s measured there).

## Teaching pass

- Mojo comptime containers are typed by length — a list of lists must
  be rectangular; jagged fixtures need unrolling or runtime construction.
- The relu branch compiles to a predicated max on NVIDIA — no divergence
  concern at one element per thread.
