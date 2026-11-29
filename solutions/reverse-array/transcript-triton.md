# reverse-array — Triton transcript

## Goal

LeetGPU #19 (easy), phase 2, Triton path: reverse a float32 array IN
PLACE (upstream marks `input` as "inout"; reference
`input[:] = torch.flip(input, [0])`). Perf shape N=25M.
`solve(inp, n)` reverses `inp` in place.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Half-array swap: threads [0, n//2) each load `p[i]` and `p[n-1-i]` and
store both swapped — every pair handled exactly once, no write-write
race, no second buffer. Odd N leaves the middle element untouched
(a self-swap). The phase-1 float4 trick (reversed block components)
isn't needed: the swap kernel already saturates DRAM.

## Development

First try passed. In-place is the only subtlety: a naive "read all,
write reversed" kernel would race with itself on the same buffer (the
spec's torch reference sidesteps this by materializing the flip first).

## Verification

`python3 harness/test_phase2.py triton reverse-array` → PASS (10 cases:
fixed patterns incl. N=1, magnitude extremes, plus random N=32/1k/10k/25M
against precomputed `torch.flip`, exact equality).

## Benchmarks (GB10, sm_121; N=25M in place, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton half-swap | 0.857 ms | 233 GB/s |
| mojo half-swap bs=256 | 0.866 ms | 231 GB/s |
| CUDA float4 swap (phase-1) | — | 216.7 GB/s (32M) |
| pytorch copy_(flip) | 1.638 ms | 122 GB/s |

233 GB/s — at the DRAM streaming peak; the pure swap pattern is 2 reads +
2 writes per pair with perfect locality on both sides.

## Teaching pass

- In-place reversal = swap halves, never "gather from mirror" alone
  (half the writes would race the reads of other threads).
- `n - 1 - offs` in index math is the whole kernel; masked tail only
  covers the half-array bound, and odd N needs no special case (middle
  element is its own mirror).
- torch's `copy_(flip)` materializes an intermediate — 2× the traffic,
  exactly the 122 vs 233 GB/s measured.
