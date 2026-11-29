# leaky-relu — Triton transcript

## Goal

LeetGPU #23 (easy), phase 2, Triton path: `out = where(x > 0, x, 0.01x)`
fp32 on the GB10 (sm_121), N up to 50M (perf shape). alpha=0.01,
atol=rtol=1e-6. `solve(inp, out, n)` fills the pre-allocated `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

BLOCK=1024 masked-tail elementwise — `tl.where(a > 0.0, a, 0.01 * a)`.
Note the strict `> 0`: at x=0 both branches give 0, so `>=` would also be
correct, but the spec's reference uses `input > 0` and matching it keeps
NaN behavior aligned too.

## Development

First try passed. No correctness iterations.

## Verification

`python3 harness/test_phase2.py triton leaky-relu` → PASS (7 cases:
sign patterns, ±1e8 extremes, 1023/4096/50M random, 1e-6 tolerance).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.leaky_relu (allocates) | 1.722 ms | 232 GB/s |
| mojo 256 | 1.729 ms | 231 GB/s |
| triton BLOCK=1024 | 1.775 ms | 225 GB/s |
| pytorch where(out=) (3-kernel eager) | 5.626 ms | 71 GB/s |
| pytorch where+copy_ (4-kernel eager) | 7.325 ms | 55 GB/s |

## Teaching pass

- `tl.where` on a loaded block is a single fused select — no eager-mode
  decomposition like torch's (condition materialization + two gathers +
  select).
- The alpha multiply only happens on the negative branch — one FMA path,
  still bandwidth-bound.
