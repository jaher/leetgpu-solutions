# swiglu — PyTorch transcript

## Goal

LeetGPU #54 (easy), phase 2, pure-torch path: `out = silu(x1) * x2` on
the GB10; `solve(inp, out, n)` fills the pre-allocated `out` (N/2
elements). No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Compose out-capable ops: `torch.sigmoid(x1, out=out)` seeds the buffer
with silu's sigmoid, then `out.mul_(x1).mul_(x2)` — silu(x1)*x2 in three
kernels with no allocation beyond the caller's buffer.

## Development

Single pass (the silu round established the composition pattern; this
adds one more mul_).

## Verification

`python3 harness/test_phase2.py pytorch swiglu` → PASS (8 cases,
1e-4/1e-5).

## Benchmarks (GB10, sm_121; N=100M input, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 2.645 ms | 227 GB/s |
| pytorch composed — kept | 6.977 ms | 86 GB/s |
| reference copy_ | 8.597 ms | 70 GB/s |

## Teaching pass

- `sigmoid(out=) → mul_ → mul_` is the allocation-free silu-gate
  composition; each mul_ reads/writes the half-size buffer (cheap
  compared to the full input).
- Slicing views (`inp[:half]`) are free — the composition works on
  views without materialization.
