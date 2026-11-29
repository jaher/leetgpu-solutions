# min-p-sampling — PyTorch transcript

## Goal

LeetGPU #104 (medium), phase 2, pure-torch path: row-wise min-p filter
on the GB10; `solve(logits, probs, min_p, b, v)` fills `probs`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

In-place chain using the out buffer as workspace:
`torch.exp(logits − mx, out=probs)` → `probs.masked_fill_(probs <
min_p, 0)` → rowwise `sum` → `probs.div_(denom)`. No allocation beyond
the (B, 1) scalars.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch min-p-sampling` → PASS (6
cases, 1e-5).

## Benchmarks (GB10, sm_121; B=64, V=128000, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton 4-kernel | 0.906 ms | 108 GB/s |
| pytorch in-place chain — kept | 1.540 ms | 64 GB/s |

## Teaching pass

- exp(out=) + masked_fill_ + div_ is the allocation-free min-p chain —
  the threshold replaces the reference's where-with-zeros (same op,
  in-place).
