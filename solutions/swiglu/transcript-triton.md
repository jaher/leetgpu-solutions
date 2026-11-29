# swiglu — Triton transcript

## Goal

LeetGPU #54 (easy), phase 2, Triton path: `out[i] = silu(x1[i]) * x2[i]`
(x1 = input[:N/2], x2 = input[N/2:]) fp32 on the GB10 (sm_121).
atol=1e-4, rtol=1e-5. Perf N=100k (launch-bound); benchmarked at 100M.
`solve(inp, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One thread per output: two loads (x1 at offs, x2 at offs+half), one
sigmoid, two multiplies. The interleaved-halves layout means each output
element reads two cache lines — the kernel is 1.5-stream (2 reads in,
1 write out).

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton swiglu` → PASS (8 cases: the
statement's [1,2,3,4], 42 zeros, ±80 and ±1e6 magnitudes, 1024/4096/100k
random, 1e-4/1e-5 tolerance).

## Benchmarks (GB10, sm_121; N=100M input, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 2.645 ms | 227 GB/s |
| pytorch composed | 6.977 ms | 86 GB/s |
| reference copy_ | 8.597 ms | 70 GB/s |

## Teaching pass

- chunk(2) semantics: the halves are CONTIGUOUS blocks, not interleaved
  — x1[i] pairs with x2[i] at i and i+N/2, not 2i and 2i+1.
- The fused kernel is 3.2× the composed-torch pace at scale (sigmoid+mul
  +mul eager = 3 kernels + an intermediate each).
