# rainbow-table — PyTorch transcript

## Goal

LeetGPU #24 (easy), phase 2, pure-torch path: FNV-1a hash applied R
times per int32 element; output uint32. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

Verbatim re-implementation of the reference's arithmetic: promote to
int64, fold the 4 byte lanes with XOR/multiply, mask to 0xFFFFFFFF each
round, repeat R times, view as uint32. int64 promotion is required
because int32 torch multiply wraps differently than the mask-and-multiply
hash spec (the hash needs unsigned 32-bit semantics, which torch int32
cannot express across `* 16777619` without overflow).

## Development

Single pass — the implementation IS the reference (that's the honest
pure-torch solution for an integer-hash spec). No out= variants: the
final `out.copy_(current.view(torch.uint32))` fills the buffer.

## Verification

`python3 harness/test_phase2.py pytorch rainbow-table` → PASS (8 cases,
exact).

## Benchmarks (GB10, sm_121; N=5M, R=10, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| mojo 256 | 0.169 ms | 237 GB/s |
| triton BLOCK=1024 | 0.182 ms | 220 GB/s |
| pytorch eager int64 chain | 84.7 ms | ~0.5 GB/s |

400× slower than the fused kernels: each hash round is ~10 eager kernels
(shift/and/xor/mul/mask) × R=10 rounds, each touching 40 MB of int64
temporaries.

## Teaching pass

- Integer bit-level specs (hashes, PRNGs) are the worst case for eager
  torch: the operator count multiplies by rounds, and int64 promotion
  quadruples the memory traffic.
- The pure-torch path is still the correct reference — use it to verify
  the fast paths, not to run them.
