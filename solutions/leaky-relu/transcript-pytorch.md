# leaky-relu — PyTorch transcript

## Goal

LeetGPU #23 (easy), phase 2, pure-torch path: `out = where(x > 0, x,
0.01x)` fp32 on the GB10; `solve(inp, out, n)` fills the pre-allocated
`out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`torch.where(inp > 0, inp, 0.01 * inp, out=out)` — torch.where DOES
accept out= (unlike F.leaky_relu, which only has inplace= that would
mutate the input and break the contract).

## Development

Measured path iterations (N=50M):
- `F.leaky_relu(inp, 0.01)` — 1.72 ms but ALLOCATES (breaks the out
  contract).
- `out.copy_(torch.where(...))` — 7.33 ms: where allocates AND copy_
  adds a full pass (4 eager kernels).
- `torch.where(..., out=out)` — 5.63 ms: still decomposes into
  condition + select kernels but saves the extra copy. This is the
  fastest form that fills the caller's buffer without touching input —
  kept, with the triton path (1.78 ms) as the performance solution.

## Verification

`python3 harness/test_phase2.py pytorch leaky-relu` → PASS (7 cases,
1e-6 tolerance).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.leaky_relu (allocates) | 1.722 ms | 232 GB/s |
| triton BLOCK=1024 | 1.775 ms | 225 GB/s |
| pytorch where(out=) — kept | 5.626 ms | 71 GB/s |
| pytorch where+copy_ | 7.325 ms | 55 GB/s |

## Teaching pass

- torch.where's out= form exists but eager where still runs multiple
  kernels (mask, select) — an out= kwarg doesn't guarantee fusion.
- F.leaky_relu's inplace=True mutates the INPUT — semantically wrong
  for an out-buffer contract even though it's the fastest library call.
- When the pure-torch path is 3× off the fused pace, that's the phase-2
  finding, not a failure: the library optimizes for allocation-avoidance
  (inplace) over buffer-filling.
