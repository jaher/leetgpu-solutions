# matrix-transpose — Modular Mojo transcript

## Goal

LeetGPU #3 (easy), phase 2, Mojo path: `output(cols, rows) =
transpose(input(rows, cols))` fp32 on the GB10 via a Mojo GPU kernel
(Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One thread per output element: `out[c*rows + r] = in[r*cols + c]`. The
transposing access relies on L2/L1 to absorb the strided side — the
pointer-kernel style can't stage 2D register tiles without smem. 16×16
blocks (the phase-1 kernel's winning edge).

## Development

Two small gates, both resolved in one pass:
- **`out` is a reserved parameter name** (already known from the gate —
  but it resurfaced as a KERNEL PARAMETER name this time: `expected
  argument name`). Renamed to `dst`.
- **Tuples aren't iterable**: `for edge in (16, 32)` fails (`'Tuple[Int,
  Int]' does not implement '__iter__'`) — enumerate with an index or
  unroll.

Verification came back worst 0.0 (exact) on all 12 cases first try.

## Verification

`python3 harness/test_phase2.py mojo matrix-transpose` → PASS (12 cases,
exact, incl. the non-tile-multiple 517×307).

## Benchmarks (GB10, sm_121; 7000×6000 fp32, 50-run mean, host clock)

| variant | time | effective bandwidth |
|---|---|---|
| mojo 16×16 blocks | 1.612 ms | 208 GB/s |
| mojo 32×32 blocks | 3.077 ms | 109 GB/s |
| triton BLOCK=64 | 1.553 ms | 216 GB/s |
| CUDA 16×16 padded smem (phase-1) | — | 209 GB/s (8192²) |

208 GB/s matches the phase-1 CUDA kernel (same access pattern); the
32×32 block collapses (fewer blocks → underutilization on a
per-element-mapped kernel).

## Teaching pass

- A transpose at DRAM peak needs no smem when each thread moves one
  element and the block edge is small enough to keep occupancy up — the
  L2 does the coalescing repair. Big blocks are the enemy here
  (32×32 lost 2.8×).
- `out` can't name a parameter (it's the output-keyword in Mojo's
  future-facing signature syntax); pointer params want neutral names.
- Mojo tuples are not Python tuples: no iteration, no spread — compile
  them away with `comptime for` or spell out the cases.
