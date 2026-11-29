# min-p-sampling — Modular Mojo transcript

## Goal

LeetGPU #104 (medium), phase 2, Mojo path: row-wise min-p filter on the
GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Four kernels: rowmax (per-lane local max into slots), maskexp (per-row
max read from a DEVICE buffer indexed by block_idx.x — one launch
covers all rows), rowsum (per-lane partial sums), norm (per-row sum
from a device buffer, one grid launch).

## Development

Two structural bugs, both from the same root — per-row scalars can't
be passed as single Float32 args when one launch must cover all rows:
1. maskexp originally took `m: Float32` — per-row launches with
   grid_dim=1 only ever processed ROW 0 (the kernel derives row from
   block_idx.x). Fix: per-row maxes into a device buffer, one grid
   launch reading mbuf[row].
2. The norm had the same flaw, PLUS the two per-row launches both
   normalized row 0 — dividing it by the sum TWICE (got = want/sum,
   exactly). Fix: per-row sums into a device buffer, one grid launch.
The general rule that emerged: any kernel whose `row = block_idx.x`
needs per-row PARAMETERS must take them as device buffers, never as
scalar args.

## Verification

`python3 harness/test_phase2.py mojo min-p-sampling` → PASS (2 cases:
the statement's 2×4 example exact ([0, 0.0900, 0.2447, 0.6652] row 0);
3×1000 random vs host fp64 at 1.9e-9).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.91 ms at B=64, V=128k).

## Teaching pass

- Per-row kernel parameters: scalar args bind to the whole launch;
  per-row values must flow through device buffers indexed by
  block_idx.x — the double-normalization bug (got = want/sum²) was the
  tell.
- grid_dim=1 launches process only row 0 when the kernel derives row
  from block_idx.x — "per-row launch" is not a thing in this API.
