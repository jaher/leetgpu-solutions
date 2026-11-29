# weight-dequantization — PyTorch transcript

## Goal

LeetGPU #64 (medium), phase 2, pure-torch path: tile-scale
dequantization on the GB10; `solve(x, s, y, m, n, ts)` fills `y`. No
custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference's own repeat_interleave expansion + mul + copy_.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch weight-dequantization` → PASS
(5 cases, 1e-5).

## Benchmarks (GB10, sm_121; 8192² fp32, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BM64×BN64 | 2.555 ms | 210 GB/s |
| pytorch repeat_interleave — kept | 7.191 ms | 75 GB/s |

## Teaching pass

- repeat_interleave writes a (8192, 8192) scale matrix (256 MB) before
  the multiply — 3× the traffic of gathering per element.
