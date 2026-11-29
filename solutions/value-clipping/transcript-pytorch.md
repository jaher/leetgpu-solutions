# value-clipping — PyTorch transcript

## Goal

LeetGPU #62 (easy), phase 2, pure-torch path: `out = clamp(x, lo, hi)`
on the GB10; `solve(inp, out, lo, hi, n)` fills `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.clamp(inp, min=lo, max=hi, out=out)` — clamp has out= (established
in the relu round).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch value-clipping` → PASS (8 cases,
1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.758 ms | 228 GB/s |
| pytorch clamp(out=) — kept | 1.766 ms | 227 GB/s |

## Teaching pass

- Library clamp with out= matches the custom kernel within 0.4% — the
  op is a pure min/max select, DRAM-bound, nothing to tune.
