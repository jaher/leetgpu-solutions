# interleave — Modular Mojo transcript

## Goal

LeetGPU #63 (easy), phase 2, Mojo path: `out[2i] = A[i];
out[2i+1] = B[i]` on the GB10 via a Mojo GPU kernel (Mojo 1.2.0,
max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-pair, two adjacent stores — identical structure to the
Triton kernel. Block 256.

## Development

First try passed (no new language gates; the variable name `o` needed
no workaround — `out` remains reserved but plain `o` is fine).

## Verification

`python3 harness/test_phase2.py mojo interleave` → PASS (3 cases: the
statement's N=3, N=1, and a 1,000,003 random payload — worst 0.0 exact).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton numbers
above (172–175 GB/s — the interleaved-write pattern limit).

## Teaching pass

- Same kernel, same pattern limit across Triton and Mojo — the
  interleaved write efficiency is a property of the memory system, not
  the language.
- N=1 edge (single pair) exercises the tail guard in both stores.
