# histogramming — Modular Mojo transcript

## Goal

LeetGPU #13 (medium), phase 2, Mojo path: int32 histogram on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Atomics-free two-level: kernel 1 = one block per 256-element chunk,
lane 0 serially bumps the block's PRIVATE 256-bin row (no cross-thread
sharing — each row is one block's alone); kernel 2 = one block per bin
summing the column across rows. The serial walk is 256 increments per
block; 3907 blocks run in parallel at 1M elements.

## Development

Compile fixes: `comptime nb0 = 3` needed for the comptime-for expected
loop; host scratch via `enqueue_create_host_buffer` (the old
UnsafePointer.alloc is deprecated AND `Pointer` has no .alloc in 1.2);
UInt64 modulus cast again.

## Verification

`python3 harness/test_phase2.py mojo histogramming` → PASS (2 cases:
[0,1,2,1,0] → [2,2,1] exact; 1,000,003 random values over 64 bins with
out-of-range sprinkles vs host counts — 0 mismatches).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the serial-per-block scheme is
correctness-first — the Triton PER=32 numbers above are the perf
reference (96 GB/s at 50M).

## Teaching pass

- Without atomics, private-per-block rows + serial bumps are the only
  route; the chunk size (256) equals the bin count so each block's row
  fits the same indexing math as the final histogram.
- UInt32 input values can't be negative — the validity check reduces to
  `v < num_bins` (the int32 sign case exists only in the torch/triton
  paths).
