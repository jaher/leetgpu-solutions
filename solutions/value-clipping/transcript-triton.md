# value-clipping — Triton transcript

## Goal

LeetGPU #62 (easy), phase 2, Triton path: `out = clamp(x, lo, hi)` with
scalar bounds fp32 on the GB10 (sm_121). atol=rtol=1e-5. Perf N=100k
(launch-bound); benchmarked at 50M. `solve(inp, out, lo, hi, n)` fills
`out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

`tl.minimum(tl.maximum(x, lo), hi)` in the standard masked-tail kernel;
lo/hi are scalar kernel args (Float32), broadcast by Triton.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton value-clipping` → PASS (8 cases:
fixed patterns incl. lo==hi degenerate, ±1e6 magnitudes, 1023/4096/100k
random with asymmetric bounds −51.24/39.51, 1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.758 ms | 228 GB/s |
| pytorch clamp(out=) | 1.766 ms | 227 GB/s |

## Teaching pass

- clamp with SCALAR bounds is a pure 2-stream op — 228 GB/s, DRAM peak;
  no lookup table or gather machinery needed (that's rainbow-table's
  "value clipping" cousin, a different problem).
- torch.clamp is one of the out=-capable ops — no composition dance.
