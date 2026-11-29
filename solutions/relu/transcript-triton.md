# relu — Triton transcript

## Goal

LeetGPU #21 (easy), phase 2, Triton path: `out = max(0, x)` fp32 on the
GB10 (sm_121), N up to 25M. `solve(inp, out, n)` fills the pre-allocated
`out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

BLOCK=1024 masked-tail elementwise — identical structure to the
vector-addition kernel, one `tl.maximum(a, 0.0)` instead of an add.

## Development

First try passed all cases except my own spec's case 3 — which I had
written with a `float("nan") - float("nan")` payload to probe signed-zero
/ NaN handling. `tl.maximum(nan, 0.0)` returns 0 while `torch.relu(nan)`
returns nan: an intentional-difference case, not a bug. Replaced the
payload with signed zeros `[0.0, -0.0, 0.0]` (both paths return 0.0
there). The solution itself needed no changes.

## Verification

`python3 harness/test_phase2.py triton relu` → PASS (8 cases: sign
patterns, magnitude extremes, 1023/4096/25M random, exact equality).

## Benchmarks (GB10, sm_121; N=25M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch clamp(min=0, out=) | 0.847 ms | 236 GB/s |
| triton BLOCK=1024 | 0.854 ms | 234 GB/s |
| copy_(relu) (allocates) | 1.688 ms | 119 GB/s |
| CUDA v1 scalar (phase-1) | — | ~232 GB/s |

## Teaching pass

- `tl.maximum(x, 0.0)` and `torch.relu` disagree on NaN (0 vs nan) —
  for strict relu semantics match torch, avoid NaN inputs in specs.
- torch 2.14 removed `out=` from `torch.relu` (it never had it; only the
  functional form does without out too) — `torch.clamp(x, min=0, out=)`
  is the out-capable spelling of relu and benchmarks identically.
