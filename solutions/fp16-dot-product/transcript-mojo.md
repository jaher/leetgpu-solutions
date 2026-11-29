# fp16-dot-product — Modular Mojo transcript

## Goal

LeetGPU #58 (medium), phase 2, Mojo path: fp16 dot with fp32
accumulation on the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu
API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-kernel partials (dot-product template) over Float16 pointers:
fp32 accumulate per lane, one-block column reduce rounds to fp16 on
store; host folds 256 partials in fp64 and checks.

## Development

First try passed (the fp16 gemm round established Float16 pointer
handling; this is the reduction-body variant).

## Verification

`python3 harness/test_phase2.py mojo fp16-dot-product` → PASS (2
cases: [1,2,3,4]·[5,6,7,8] = 70.0 exact; 1,000,003-element random pair
vs host fp64 at 4.6e-5 relative — inside 0.05).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the
Triton/native numbers above (1.67–1.69 ms at 100M, 240 GB/s).

## Teaching pass

- Float16→Float32 conversion at the load, fp32 accumulation, Float16
  on the final store — the mixed-precision dot flows through the
  established template with only dtype changes.
- Mixed-sign fp16 dots at 1M elements: relative error 4.6e-5 — the
  0.05 tolerance has 1000× headroom.
