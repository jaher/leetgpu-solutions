# rainbow-table — Modular Mojo transcript

## Goal

LeetGPU #24 (easy), phase 2, Mojo path: FNV-1a applied R times per
int32 element on the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu
API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

UInt32 device kernel: `cur` flows between rounds; each round folds the
4 bytes of `cur` into a fresh accumulator starting at the offset basis
(same accumulator/value separation as the Triton fix). Wraparound is
native UInt32. Host buffers carry the int32 bit patterns as uint32
(reinterpretation is exact for R≥1 since the hash output is 32-bit).

## Development

Three Mojo 1.2 gates this round:
1. **UInt32 shifts need UInt32 shift amounts**: `cur >> (byte_pos * 8)`
   fails (`Int` doesn't convert to `UInt32` for `__rshift__`) — every
   shift site needs `var sh = UInt32(byte_pos * 8)`.
2. **Dead kernels still must parse**: a stub kernel taking Float32
   pointers (leftover from a reinterpretation idea) had to go — unused
   declarations aren't pruned before type-checking.
3. **No comptime-from-runtime indexing**: `comptime seed = seeds[i]`
   with runtime `i` fails ("cannot use a dynamic value in comptime
   initializer") — replaced the comptime expected-value table with a
   host loop calling a plain `fnv_host` function.

## Verification

`python3 harness/test_phase2.py mojo rainbow-table` → PASS (2 cases:
[123,456,789] R=2 and a 1,000,003-element random payload R=10 — 0
mismatches, exact).

## Benchmarks (GB10, sm_121; N=5M, R=10, 20-run mean, host clock)

| variant | time | effective bandwidth |
|---|---|---|
| mojo 256 | 0.169 ms | 237 GB/s |
| triton BLOCK=1024 | 0.182 ms | 220 GB/s |
| pytorch eager | 84.7 ms | ~0.5 GB/s |

## Teaching pass

- UInt32 arithmetic is the natural hash width in Mojo: mod-2^32 wraps,
  shifts stay in-type (with UInt32 amounts), and the byte lanes extract
  with `>> sh & 0xFF`.
- Bit-pattern reinterpretation between int32 and uint32 is free at the
  buffer level (same 4 bytes) — the kernel never needs a bitcast when R≥1
  makes the output unsigned anyway.
- Mojo fails fast on mixing Int and UInt32 — stricter than CUDA's C
  implicit conversions, and the errors name the exact trait missing.
