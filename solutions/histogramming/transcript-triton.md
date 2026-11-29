# histogramming — Triton transcript

## Goal

LeetGPU #13 (medium), phase 2, Triton path: count int32 values in
[0, num_bins) into bins (skipping out-of-range), exact compare. Perf
N=50M, 256 bins.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Two-level with per-program private rows: each program (PER=32 chunks of
BLOCK=1024 elements) bumps its OWN 256-bin row via `tl.atomic_add(row +
v)` — contention is bounded within one program's 32k elements; a
column-sum kernel folds the rows into the final histogram. num_bins is
runtime with a masked tail; the atomic mask also enforces the
[0, num_bins) validity range.

## Development

**Contention sweep**: one-block-per-chunk (48828 programs) gave 7.84 ms
(26 GB/s) — every program hammering its own row is fine, but 48k rows ×
column-sum reads got heavy; the real cost was 32k atomics per program
issuing from 1024 threads at once. Giving each program PER=4/8/16/32
chunks (fewer programs, same total work): 3.16 / 2.39 / 2.12 / 2.09 ms
— PER=32 lands at 96 GB/s (3.7×). No correctness changes.

## Verification

`python3 harness/test_phase2.py triton histogramming` → PASS (6 cases:
the statement's [0,1,2,1,0], out-of-range values, 1023/4096/50M random,
exact vs bincount).

## Benchmarks (GB10, sm_121; N=50M, 256 bins, 10-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton PER=32 private rows | 2.094 ms | 96 GB/s |
| triton PER=16 | 2.122 ms | 94 GB/s |
| triton one-chunk-per-block (first) | 7.839 ms | 26 GB/s |
| pytorch bincount | 10.736 ms | 19 GB/s |
| CUDA per-block smem hist (phase-1, 32M) | — | ~200 GB/s |

The atomic-in-global-row scheme can't match the phase-1 smem-private
histogram (shared-memory atomics don't touch DRAM/L2); recorded as the
Triton global-memory structure's ceiling.

## Teaching pass

- Histogram without smem: give each PROGRAM a private global row and
  amortize it over many chunks (PER) — fewer rows and better atomic
  locality per row.
- tl.atomic_add with a validity mask fuses the range filter and the
  increment in one instruction.
- torch.bincount sorts — 5× slower than even the global-atomic scheme.
