# geglu — PyTorch transcript

## Goal

LeetGPU #65 (easy), phase 2, pure-torch path: `out = x1 * gelu(x2)` (x2
gated, erf-exact) on the GB10; `solve(inp, out, n)` fills `out`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Compose out-capable ops: `torch.erf(x2/√2, out=out)` seeds the buffer,
then `out.mul_(0.5).mul_(x2).add_(x2*0.5).mul_(x1)` builds
0.5*x2*(1+erf) * x1 = x1*gelu(x2) in place (a*(1+e) = a + a*e = a*e +
a, spelled as mul/add on halves).

## Development

Single pass; verified the composition algebra against the reference
before running (out = 0.5*e*x2 + 0.5*x2 then *x1 — the add_ term
reconstructs the "+1" half).

## Verification

`python3 harness/test_phase2.py pytorch geglu` → PASS (7 cases, 1e-4).

## Benchmarks (GB10, sm_121; N=100M input, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 2.694 ms | 223 GB/s |
| reference copy_ (eager) | 13.960 ms | 43 GB/s |
| pytorch composed — kept | 14.884 ms | 40 GB/s |

## Teaching pass

- The composition is 5 kernels here (erf, mul, mul, add, mul) — the
  more algebra needed to spell an activation without allocation, the
  closer it gets to just materializing the reference.
- Custom kernels pay for themselves at 5× on any multi-op gated
  activation.
