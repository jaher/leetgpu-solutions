# prefix-sum — PyTorch transcript

## Goal

LeetGPU #16 (medium), phase 2, pure-torch path: inclusive cumsum on the
GB10; `solve(inp, out, n)` fills `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`out.copy_(torch.cumsum(inp, dim=0))` — torch's fused scan kernel.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch prefix-sum` → PASS (7 cases,
0.01 tolerance).

## Benchmarks (GB10, sm_121; N=250k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| torch.cumsum (allocates) | 0.0074 ms | 271 GB/s |
| pytorch cumsum + copy_ — kept | 0.0111 ms | 181 GB/s |
| triton 3-kernel BLOCK=2048 | 0.0187 ms | 107 GB/s |

## Teaching pass

- torch.cumsum is a single fused kernel at 271 GB/s — scans are one of
  the library's best paths; the copy_ tax is 50% at this small size.
