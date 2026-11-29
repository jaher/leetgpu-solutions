# categorical-cross-entropy-loss — PyTorch transcript

## Goal

LeetGPU #25 (medium), phase 2, pure-torch path: mean cross-entropy loss
on the GB10; `solve(logits, labels, loss, n, c)` fills the 1-element
tensor. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Rowwise torch chain: `m = max(logits, dim=1)`, `lse = m + log(sum(exp
(logits − m[:,None]), dim=1))`, `gather` the true logits, mean the
difference. (F.cross_entropy would also work — measured separately
below — but the explicit chain mirrors the reference and keeps every
step visible.)

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch categorical-cross-entropy-loss`
→ PASS (6 cases, 1e-5).

## Benchmarks (GB10, sm_121; N=10000, C=1000, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-parallel | 0.182 ms | 440 GB/s* |
| F.cross_entropy | 0.404 ms | 198 GB/s |
| pytorch rowwise chain — kept | 1.085 ms | 74 GB/s |

## Teaching pass

- The explicit chain is 2.7× F.cross_entropy (each op materializes a
  (N, C) or (N,) intermediate); F.cross_entropy fuses the chain into
  ~2 kernels.
- gather with long indices handles the int32 label tensor directly.
