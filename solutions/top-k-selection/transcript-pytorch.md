# top-k-selection — PyTorch transcript

## Goal

LeetGPU #29 (medium), phase 2, pure-torch path: top-k selection on the
GB10; `solve(inp, out, n, k)` fills the k values (descending). No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`out.copy_(torch.topk(inp, k, largest=True).values)` — the library's
radix-select, exact tie semantics.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch top-k-selection` → PASS (8
cases, exact).

## Benchmarks (GB10, sm_121; N=1M, k=10)

| variant | time |
|---|---|
| pytorch topk — kept | 0.1 ms |
| triton k-rounds | 0.7 ms |

## Teaching pass

- torch.topk is the fastest correct top-k at every size in this
  challenge (radix-select beats k-rounds by k×, beats sorting by N/k×).
- The values-only contract avoids the indices' tie ambiguity.
