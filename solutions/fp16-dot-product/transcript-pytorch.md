# fp16-dot-product — PyTorch transcript

## Goal

LeetGPU #58 (medium), phase 2, pure-torch path: fp16 dot with fp32
accumulation on the GB10; `solve(a, b, result, n)` fills the fp16
1-element tensor. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`result[0] = torch.dot(a.float(), b.float()).half()` — the reference's
arithmetic.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch fp16-dot-product` → PASS (7
cases, 0.05).

## Benchmarks (GB10, sm_121; N=100M fp16, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| torch.dot fp16 native | 1.668 ms | 240 GB/s |
| triton partials | 1.690 ms | 237 GB/s |
| pytorch float() dot — kept | 8.482 ms | 47 GB/s |

## Teaching pass

- The native fp16 torch.dot is 5× the upcast path and equally correct
  under the 0.05 tolerance — the reference's upcast is documentation.
- (The kept path mirrors the reference for the contract; the native
  variant is the perf option.)
