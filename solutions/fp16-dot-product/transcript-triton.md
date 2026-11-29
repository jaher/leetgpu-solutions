# fp16-dot-product — Triton transcript

## Goal

LeetGPU #58 (medium), phase 2, Triton path: `result[0] = A·B` with fp16
inputs/outputs and fp32 accumulation, atol=rtol=0.05. Perf N=100M
(800 MB of fp16).

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Two kernels (dot-product template): per-block fp16 loads converted to
fp32, mul+sum partials; one-block reduce writes fp16 directly into the
result (the .half() round-trip happens in the store).

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton fp16-dot-product` → PASS (7
cases: fixed patterns incl. [100]·[200] magnitudes, 1023/4096/100M
random, 0.05 vs the fp32-upcast reference).

## Benchmarks (GB10, sm_121; N=100M fp16, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| torch.dot fp16 native | 1.668 ms | 240 GB/s |
| triton partials | 1.690 ms | 237 GB/s |
| pytorch float() dot — kept | 8.482 ms | 47 GB/s |

## Teaching pass

- The fp16 native dot is at the DRAM peak (240 GB/s across 400 MB of
  fp16 input); the .float() upcast materializes 2 fp32 copies — 5× the
  traffic.
- fp16 loads → fp32 conversion → fp32 tree sum keeps the accumulation
  clean; the 0.05 tolerance would even absorb fp16 accumulation at
  these magnitudes, but there's no reason to risk it.
