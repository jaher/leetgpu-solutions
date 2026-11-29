# interleave — PyTorch transcript

## Goal

LeetGPU #63 (easy), phase 2, pure-torch path: `output[0::2] = A;
output[1::2] = B` on the GB10; `solve(a, b, out, n)` fills `out`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Strided-slice assignment — the reference's own idiom, directly writable
into the caller's buffer (views, no allocation).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch interleave` → PASS (6 cases,
exact).

## Benchmarks (GB10, sm_121; N=25M/array, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.748 ms | 172 GB/s |
| pytorch strided slices — kept | 3.107 ms | 97 GB/s |

## Teaching pass

- Strided-slice writes (`out[0::2] = a`) are 2 strided kernels — 43 GB/s
  slower each-way than the fused pair-store.
- The slice-assignment form is still the correct contract-fill (writes
  into the caller's tensor views, no allocation).
