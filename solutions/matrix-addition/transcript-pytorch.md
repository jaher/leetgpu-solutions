# matrix-addition — PyTorch transcript

## Goal

LeetGPU #8 (easy), phase 2, pure-torch path: `C = A + B` on the GB10;
`solve(a, b, c, n)` fills `c`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.add(a, b, out=c)` — one line, out=-capable.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch matrix-addition` → PASS (5
cases, exact).

## Benchmarks (GB10, sm_121; N=4096, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch add(out=) — kept | 0.883 ms | 228 GB/s |
| triton BLOCK=1024 | 0.891 ms | 226 GB/s |

## Teaching pass

- Same lesson as vector-addition: the library elementwise kernel is the
  bandwidth floor; nothing to add.
