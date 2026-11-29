# gelu — PyTorch transcript

## Goal

LeetGPU #124 (easy), phase 2, pure-torch path: exact-erf GELU on the
GB10; `solve(x, y, n)` fills `y`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`y.copy_(F.gelu(x, approximate="none"))` — F.gelu has no out= kwarg;
copy_ fills the caller's buffer.

## Development

Single pass. `approximate="none"` is required: the default in F.gelu is
'none', but the tanh variant would fail 1e-5 — spelled explicitly for
clarity.

## Verification

`python3 harness/test_phase2.py pytorch gelu` → PASS (9 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.gelu (allocates) | 1.730 ms | 231 GB/s |
| triton erf | 1.746 ms | 229 GB/s |
| pytorch copy_(gelu) — kept | 3.573 ms | 112 GB/s |

## Teaching pass

- F.gelu allocates; the out-contract copy_ doubles the traffic (112
  GB/s) — same pattern as leaky-relu's where+copy_. When the op has no
  out=, either accept the copy or move to a custom kernel.
