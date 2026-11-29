# silu — Triton transcript

## Goal

LeetGPU #52 (easy), phase 2, Triton path: `out = x * sigmoid(x)` fp32 on
the GB10 (sm_121). atol=rtol=1e-5. Perf shape N=50k (tiny, launch-bound);
benchmarked at 50M for the bandwidth picture. `solve(inp, out, n)` fills
`out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

`x * tl.sigmoid(x)` in the standard masked-tail kernel. IEEE semantics
handle the ±50 saturation tails: sigmoid(50) = 1.0 (out = x),
sigmoid(-50) = 0.0 (out = 0), no overflow concerns in fp32 for |x| ≤ 50.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton silu` → PASS (8 cases: basic
values, zeros, ±20/±50 tails, 1e-6 magnitudes, 1023/4096/50k random,
1e-5 tolerance).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean — perf shape is 50k/launch-bound)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.721 ms | 232 GB/s |
| F.silu (allocates) | 1.792 ms | 223 GB/s |
| pytorch sigmoid(out=)+mul_ | 4.315 ms | 93 GB/s |

At the real perf shape (N=50k) all variants are ~5 µs launch-bound.

## Teaching pass

- `tl.sigmoid` is the fp32-exact sigmoid (1/(1+exp(-x))); no precision
  pitfalls at the spec's |x| ≤ 50 range.
- The composed torch path (sigmoid out= + mul_) is 2 kernels + in-place
  write — 4.6× off the fused pace at scale, exactly like gelu's copy_
  pattern.
