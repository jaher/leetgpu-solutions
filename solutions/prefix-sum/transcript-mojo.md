# prefix-sum — Modular Mojo transcript

## Goal

LeetGPU #16 (medium), phase 2, Mojo path: inclusive scan on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

A scan is inherently cross-lane — with no smem and no atomics in this
driver path, the scheme is: kernel 1 = one thread PER BLOCK serially
scans its 4096-element chunk (62 blocks in parallel at 250k, each
doing 4096 sequential adds) and writes the block total; HOST scans the
≤62 totals into exclusive offsets; kernel 2 adds offsets elementwise
in parallel (256 threads/block striding the chunk).

## Development

Two fixes:
1. **block_dim=4096 exceeds the 1024 hardware limit** —
   CUDA_ERROR_INVALID_VALUE at launch. The offset-add kernel's
   block_dim must be ≤1024 (256 used, with a strided loop).
2. The fp64-host-reference scaled gate (1e-4) is too tight for a 1M-term
   fp32 scan — device-vs-fp64 drift on individual elements exceeds it.
   Switched the Mojo gate to the UPSTREAM tolerance (atol=rtol=0.01),
   which the challenge chose precisely for this drift.

## Verification

`python3 harness/test_phase2.py mojo prefix-sum` → PASS (2 cases:
[1,2,3,4] → [1,3,6,10] exact; 1,000,003-element random scan with 0
violations at the upstream 0.01 tolerance on a 2000-point subsample).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the serial-scan structure is
correctness-first (62-way parallelism at 250k) — the fused
Triton/pytorch paths above are the performance reference.

## Teaching pass

- block_dim is hardware-capped at 1024 (CUDA_ERROR_INVALID_VALUE
  otherwise) — size the striding loop to the block, not the chunk.
- The upstream 0.01 tolerance exists BECAUSE fp32 scans drift: matching
  the challenge's own tolerance in the self-check is correct, not
  sloppy (the fp64-host-vs-fp32-device gap grows linearly with N).
- Serial per-block scans + host-scanned offsets = a correct scan
  without smem/atomics, at the cost of intra-block parallelism; fine
  for phase-2 verification, not for perf records.
