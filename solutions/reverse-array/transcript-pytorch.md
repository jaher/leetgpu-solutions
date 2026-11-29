# reverse-array — PyTorch transcript

## Goal

LeetGPU #19 (easy), phase 2, pure-torch path: reverse a float32 array IN
PLACE on the GB10. `solve(inp, n)` reverses `inp`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`inp.copy_(inp.flip(0))` — `flip` creates a reversed-view copy which
`copy_` writes back. Two passes over memory (unavoidable in pure torch:
there is no in-place swap primitive).

## Development

Single pass. Alternatives: `torch.flip(inp, [0], out=)` doesn't exist for
flip; index_select with a reversed arange allocates the index tensor
(slower); `inp[:] = inp.flip(0)` is the same op spelled differently.

## Verification

`python3 harness/test_phase2.py pytorch reverse-array` → PASS (10 cases,
exact equality).

## Benchmarks (GB10, sm_121; N=25M in place, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton half-swap | 0.857 ms | 233 GB/s |
| pytorch copy_(flip) | 1.638 ms | 122 GB/s |
| CUDA float4 swap (phase-1) | — | 216.7 GB/s (32M) |

## Teaching pass

- Pure-torch in-place reversal costs 2× the traffic of a swap kernel —
  `flip` always materializes. The harness contract (reverse the buffer
  itself) makes this the floor for the library path.
- `copy_` into the tensor's own reversed view is safe (torch sequences
  the copy after materializing the source), unlike raw CUDA aliasing.
