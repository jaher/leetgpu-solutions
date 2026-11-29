# reduction — Triton transcript

## Goal

LeetGPU #4 (medium), phase 2, Triton path: sum N fp32 values into
`out[0]`; the reference sums in fp64 (atol=rtol=1e-5 vs that). Perf
N=4M. `solve(inp, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per BLOCK=1024 chunk: masked load, `tl.sum` (tree within the
block), `tl.atomic_add` into the output — the phase-1 CUDA kernel's
structure (per-block atomicAdd), with `out.zero_()` before launch.

## Development

First try passed. The fp32 tree-sum vs the fp64 reference: all-positive
[0,1000] test values keep the relative error ~1e-6 (well under 1e-5);
the mixed-sign fixed cases are small-N (≤100) where fp32 is exact
enough. Same argument as the phase-1 kernel.

## Verification

`python3 harness/test_phase2.py triton reduction` → PASS (8 cases:
fixed patterns incl. ±1e6 magnitudes, 1023/4096/4M random, 1e-5 vs
fp64 reference).

## Benchmarks (GB10, sm_121; N=4M, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton atomic tree | 0.0171 ms | 979 GB/s* |
| torch.sum fp32 | 0.0192 ms | 875 GB/s* |
| pytorch double-sum (kept for contract) | 0.3452 ms | 49 GB/s |

*Above the 232 GB/s DRAM peak because the 16 MB input is L2-resident
across the 50 benchmark reps (24 MB L2); a cold-cache run lands at the
streaming peak (phase-1 measured 249 GB/s read-only at N=32M).

## Teaching pass

- `tl.sum` inside a program + one atomic per program = the standard
  Triton reduction ladder; no cross-block tree needed at these sizes.
- The 4M-element input is L2-resident on GB10 (24 MB) — benchmark
  numbers above DRAM peak are real, not a bug; note the cache state.
- torch's double() upcast materializes a fp64 copy (2× traffic + a
  conversion kernel) — 20× the fp32 sum; needed only for the fp64
  reference contract.
