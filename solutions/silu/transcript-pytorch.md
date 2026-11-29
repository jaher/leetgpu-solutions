# silu — PyTorch transcript

## Goal

LeetGPU #52 (easy), phase 2, pure-torch path: `out = x * sigmoid(x)` on
the GB10; `solve(inp, out, n)` fills the pre-allocated `out`. No custom
CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.sigmoid(inp, out=out)` then `out.mul_(inp)` — two out-capable ops
composed (F.silu has no out= in torch 2.14, same API consolidation gap
as relu).

## Development

First attempt `F.silu(inp, out=out)` → TypeError (no out= kwarg). The
composed sigmoid/mul_ path fills the buffer without touching input.

## Verification

`python3 harness/test_phase2.py pytorch silu` → PASS (8 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.721 ms | 232 GB/s |
| F.silu (allocates) | 1.792 ms | 223 GB/s |
| pytorch sigmoid(out=)+mul_ — kept | 4.315 ms | 93 GB/s |

## Teaching pass

- Composing out=-capable ops is the general recipe when the named op
  lacks out= — sigmoid(out=) + mul_ is exactly silu in two kernels.
- At the actual perf shape (50k) everything is launch-bound; the
  composition tax only shows at scale.
