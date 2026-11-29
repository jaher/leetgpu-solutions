# prefix-sum — Triton transcript

## Goal

LeetGPU #16 (medium), phase 2, Triton path: inclusive scan of N fp32
values (atol=rtol=0.01 — loose because fp32 running sums drift), on the
GB10 (sm_121). Perf N=250k. `solve(inp, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Three kernels: per-block `tl.cumsum` (inclusive) + block-total store;
one-block scan of the ≤122 partials; per-block offset add
(`scanned_partials[pid-1]`, exclusive). tl.cumsum gives the block scan
in one op — the Blelloch detail is the compiler's.

## Development

Config sweep: BLOCK=1024: 0.0822 ms; BLOCK=2048: **0.0187 ms**; 4096:
0.0189 ms. The 3-kernel structure is 2.5× off torch.cumsum's single
fused kernel (0.0074 ms) — launch overhead dominates at 250k.

## Verification

`python3 harness/test_phase2.py triton prefix-sum` → PASS (7 cases:
[1,2,3,4], N=1, zeros, alternating ±1, 1023/4096/250k random, 0.01
tolerance).

## Benchmarks (GB10, sm_121; N=250k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| torch.cumsum (allocates) | 0.0074 ms | 271 GB/s |
| pytorch cumsum + copy_ | 0.0111 ms | 181 GB/s |
| triton 3-kernel BLOCK=2048 (kept) | 0.0187 ms | 107 GB/s |
| triton BLOCK=1024 (first) | 0.0822 ms | 24 GB/s |

## Teaching pass

- tl.cumsum + partials + offset-add is the minimal correct multi-block
  scan in Triton; the fused library scan wins at every size here
  (single kernel, no launch gaps).
- BLOCK sizing matters more than in reductions (4.4× from 1024→2048):
  the scan's per-block work is serial-ish, so fewer, bigger blocks
  amortize the launch + partials traffic.
