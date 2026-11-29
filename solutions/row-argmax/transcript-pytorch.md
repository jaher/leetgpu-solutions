# row-argmax — PyTorch transcript

## Goal

LeetGPU #126 (medium), phase 2, pure-torch path: row-wise argmax with
lowest-index ties on the GB10; `solve(logits, output, b, v)` fills the
int32 output. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference's own idiom: row max → where(logits == max, cols, V) →
min over columns → int32. Three (N, V)-sized intermediates — slow but
contract-exact.

## Development

Single pass. torch.max(dim=1).indices is 11× faster but its tie
behavior is implementation-defined — unusable for the exact-compare
contract.

## Verification

`python3 harness/test_phase2.py pytorch row-argmax` → PASS (6 cases,
exact incl. ties).

## Benchmarks (GB10, sm_121; B=256, V=128000, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-loop | 0.527 ms | 249 GB/s |
| torch.max indices (ties undefined) | 0.554 ms | 236 GB/s |
| pytorch where+min — kept | 6.092 ms | 22 GB/s |

## Teaching pass

- Contract-exact tie handling in pure torch costs 11×: the where+min
  idiom materializes three (B, V) tensors. The custom kernel gets both
  correctness and the streaming peak.
