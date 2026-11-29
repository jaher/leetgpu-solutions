# top-k-selection — Modular Mojo transcript

## Goal

LeetGPU #29 (medium), phase 2, Mojo path: top-k selection on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

k-rounds argmax + single-index mask (matches the Triton structure):
max-partials → host fold → first-index partials → host fold (min over
block-firsts) → value to the output (host buffer, one final copy) →
mask-one kernel.

## Development

**The missing-synchronize bug**: the first run's host folds read the
partials buffers WITHOUT ctx.synchronize() after the copy-back —
garbage values (m=0.0, gidx = 0x3F800000 = float bits of 1.0), rounds
returned [-, -, 5]-shaped nonsense. Every earlier kernel synchronized
before its host fold; the round-loop structure skipped it. Fixed with
synchronize() after each copy-back (4 sites). This is the strongest
argument yet for a "read device memory only after synchronize"
convention — the failure was silent garbage, not an error.

## Verification

`python3 harness/test_phase2.py mojo top-k-selection` → PASS (2 cases:
[1,5,3,2,4]/k=3 → [5,4,3] exact; 50,003 random values over a
1000-value domain (heavy duplicates) with k=10 vs a count-sort
reference — 0 mismatches).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the k-rounds structure's pace is the
Triton number above (0.7 ms at 1M/10 — O(k) passes).

## Teaching pass

- enqueue_copy is ASYNC: any host read of a copied buffer needs
  ctx.synchronize() first — the round-loop pattern's per-iteration
  folds made this easy to forget, and the failure was silent garbage
  (not an error), caught only by the exact expected values.
- Writing results to a host buffer and doing ONE final device copy
  avoids the per-round copy ordering hazard entirely.
- The mask-by-index rule (not value) applies in Mojo identically.
