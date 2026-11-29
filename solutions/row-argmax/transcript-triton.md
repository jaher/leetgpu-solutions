# row-argmax — Triton transcript

## Goal

LeetGPU #126 (medium), phase 2, Triton path: row-wise argmax with ties
resolved to the SMALLEST column index (exact int32 compare). Perf
B=256, V=128000.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per row; V-chunked loop (BLOCK=1024) tracking (max,
first-index): within a chunk the candidate index is
`tl.min(where(val == chunk_max, cc, V))`, and across chunks the update
is STRICTLY greater (`bmax > m`) so ties keep the earlier chunk's
index. V is runtime (128k → 125 chunks/row).

## Development

First try passed — the sequential chunk loop makes tie semantics
structural (chunks are visited in column order). The Mojo port's
parallel-lane fold needed an explicit index tiebreak (see that
transcript); this kernel has no such hazard.

## Verification

`python3 harness/test_phase2.py triton row-argmax` → PASS (6 cases:
statement rows, N=1, a forced tie [2,7,7,1] → 1, and random shapes
4×16 / 64×1023 / 256×128000 with forced ties every V/4 columns, exact).

## Benchmarks (GB10, sm_121; B=256, V=128000, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-loop | 0.527 ms | 249 GB/s |
| torch.max(dim=1).indices | 0.554 ms | 236 GB/s |
| pytorch where+min (reference idiom) | 6.092 ms | 22 GB/s |

249 GB/s — at the DRAM streaming peak (read-only). Note torch.max's
INDEX tie behavior is implementation-defined; the where+min reference
idiom is the contract-correct tie handling (11.6× slower).

## Teaching pass

- Argmax-with-lowest-index-ties in Triton: sequential chunk scan +
  `min(where(...))` per chunk + strict-greater across chunks — tie
  correctness falls out of the column ordering for free.
- torch.max's tie choice is NOT guaranteed smallest-index; the
  reference builds it explicitly (where + min) — a custom kernel is
  both faster AND contract-exact here.
