# count-array-element — Triton transcript

## Goal

LeetGPU #43 (medium), phase 2, Triton path: `output[0] = count(x == K)`
int32, exact compare. Perf N=100M (400 MB read).

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Two-kernel partials (dot-product template, int32): per-block
`tl.sum((x == K).to(int32))` into a partials buffer; one-block reduce
into the output.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton count-array-element` → PASS (8
cases: fixed patterns incl. the absent-value → 0 case and negatives,
1023/4096/100M random with K=501010 (absent → 0), exact).

## Benchmarks (GB10, sm_121; N=100M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton partials | 1.681 ms | 238 GB/s |
| pytorch (==).sum() | 9.705 ms | 41 GB/s |
| CUDA two-per-thread tree (phase-1, 32M) | — | ~243 GB/s |

238 GB/s — at the DRAM streaming peak for a read-only pass.

## Teaching pass

- Equality-count is a reduction with a compare body — the two-kernel
  template's third body variant (sum, mul-sum, compare-count).
- torch's `(x == K).sum()` materializes a bool tensor then reduces —
  5.8× the fused kernel at 100M.
