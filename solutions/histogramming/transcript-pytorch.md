# histogramming — PyTorch transcript

## Goal

LeetGPU #13 (medium), phase 2, pure-torch path: bincount histogram on
the GB10; `solve(inp, histogram, n, num_bins)` fills the tensor. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`histogram.zero_()` then bincount over the validity-masked values
(the reference's own two lines).

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch histogramming` → PASS (6 cases,
exact).

## Benchmarks (GB10, sm_121; N=50M, 256 bins, 10-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton PER=32 private rows | 2.094 ms | 96 GB/s |
| pytorch bincount — kept | 10.736 ms | 19 GB/s |

## Teaching pass

- bincount internally sorts (or uses atomics on a compacted copy) — the
  mask + compaction pass doubles the traffic at 50M.
