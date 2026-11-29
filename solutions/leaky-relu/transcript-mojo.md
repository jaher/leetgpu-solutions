# leaky-relu — Modular Mojo transcript

## Goal

LeetGPU #23 (easy), phase 2, Mojo path: `out = where(x > 0, x, 0.01x)`
fp32 on the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

One-thread-per-element, `if v <= 0: v = 0.01 * v` (x=0 maps to 0 either
way; the branch is predicated). Block 256.

## Development

One comptime indexing refinement: indexing a comptime ARRAY from inside
a runtime loop fails (`not ImplicitlyCopyable`) even under `comptime
for` — extracting into a `comptime wi = want0[i]` binding first makes
the compiler fold the index. Tuples + comptime bindings are the safe
fixture pattern (same lesson as matrix-multiplication's `comptime for`).

## Verification

`python3 harness/test_phase2.py mojo leaky-relu` → PASS (2 cases: the
statement's [1,-2,3,-4]→[1,-0.02,3,-0.04] and a 1,000,003-element random
payload vs host reference — worst 0.0 exact).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean, host clock)

| variant | time | effective bandwidth |
|---|---|---|
| mojo 256 | 1.729 ms | 231 GB/s |
| F.leaky_relu (allocates) | 1.722 ms | 232 GB/s |
| triton BLOCK=1024 | 1.775 ms | 225 GB/s |

231 GB/s — DRAM streaming peak for the 2-stream elementwise op.

## Teaching pass

- `comptime` bindings chain: `comptime for` + `comptime wi = arr[i]` +
  `Float32(wi)` is the pattern that materializes fixture constants;
  direct indexing inside arithmetic doesn't fold.
- A predicated multiply-select kernel saturates DRAM the same as the
  library's — the elementwise op floor is the memory system, not the ALU.
