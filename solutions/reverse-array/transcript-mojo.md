# reverse-array — Modular Mojo transcript

## Goal

LeetGPU #19 (easy), phase 2, Mojo path: in-place reversal of a float32
array on the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Half-swap kernel (identical to the Triton design): threads [0, n//2)
swap `p[i]` and `p[n-1-i]`. Block 256 (swept 256/512/1024 at 25M — below).

## Development

Two fixes on the way to green:
1. **Int/Int32 arithmetic is strict**: `tid < half` failed because
   `block_idx.x * block_dim.x` yields Int but `half` (from `n // 2`, n:
   Int32) was Int32 — `__lt__` has no mixed overload. Lifted the index
   math to Int with explicit `Int(...)` conversions (Int32 is only for
   kernel ARGUMENTS, not their derived values).
2. **Verification by palindrome is wrong**: an in-place-reversed array
   is only palindromic if the original was. The self-check must compare
   against a host-precomputed reversal (`hexpect[i] = hp[n-1-i]` before
   launch). First run failed exactly as the math predicts (worst 11.4 on
   the [1,2,3,4] case).

## Verification

`python3 harness/test_phase2.py mojo reverse-array` → PASS (4 cases:
n=4, 1, 30, 1000003 — odd + non-block-multiple — worst 0.0 exact).

## Benchmarks (GB10, sm_121; N=25M in place, 20-run mean, host clock)

| variant | time | effective bandwidth |
|---|---|---|
| mojo bs=256 | 0.866 ms | 231 GB/s |
| mojo bs=512 | 0.924 ms | 216 GB/s |
| mojo bs=1024 | 0.921 ms | 217 GB/s |
| triton half-swap | 0.857 ms | 233 GB/s |
| CUDA float4 swap (phase-1) | — | 216.7 GB/s (32M) |

## Teaching pass

- Mojo's scalar types don't mix: Int (host index math) and Int32 (kernel
  args) need explicit casts at the boundary; do all device-side index
  math in Int after converting arguments once.
- A Mojo helper function taking a DeviceBuffer needs the buffer type
  imported — and `DeviceBuffer` isn't exported from `max.gpu` in this
  wheel; inline per-case code in main() instead.
- Mojo tuples don't iterate (`for x in (a, b, c)` fails) — unroll.
