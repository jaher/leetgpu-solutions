# weight-dequantization — Modular Mojo transcript

## Goal

LeetGPU #64 (medium), phase 2, Mojo path: tile-scale dequantization on
the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One thread per element: row/col from the flat index, scale index via
two integer divides, one multiply. S (tiny) stays L1-resident.

## Development

First kernel run had worst 2.98e-8 vs a 0 gate — one-ulp fp32 product
noise (host reference computes the same product; the divide-based scale
index is exact). Loosened the gate to the upstream 1e-5.

## Verification

`python3 harness/test_phase2.py mojo weight-dequantization` → PASS (2
cases: the fixed 4×4/T=2 expansion exact; 517×307/T=64 random vs host
reference at 3e-8 absolute).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (2.56 ms at 8192², 210 GB/s).

## Teaching pass

- Integer division for tile-scale indexing (`row // t * sc + col // t`)
  is exact for non-negative values — the whole dequant map is 3 ints
  and 1 multiply per element.
- A "worst 2.98e-8 vs gate 0" failure is fp32 ulp noise, not a bug —
  gate at the upstream tolerance, not zero, whenever the reference
  does arithmetic (same lesson as geglu's cancellation tail).
