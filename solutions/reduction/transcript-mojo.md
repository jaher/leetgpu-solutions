# reduction — Modular Mojo transcript

## Goal

LeetGPU #4 (medium), phase 2, Mojo path: sum N fp32 values into
`out[0]` on the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-kernel tree (the 1.2 pointer API has NO device float atomic —
probed: `max.gpu.atomic` doesn't exist and `Pointer.atomic_add` isn't a
method — and this driver path exposes no shared memory):
- kernel 1: one block per 4096-element chunk; the block's 256 threads
  stride over the chunk, each writing its private partial to
  `partials[bid*256 + lane]` (no collisions);
- kernel 2: one block; lane L sums `partials[b*256 + L]` across all b
  and writes `dst[L]`; the HOST adds the 256 values (trivial).
Same tree shape as the phase-1 atomicAdd kernel, minus the atomics.

## Development

Two fixes:
1. `out` is a reserved parameter name (again) → `dst`.
2. The final kernel's block-loop started at `b = lane` (copy of the
   strided pattern) instead of `b = 0` — only lane 0 ever accumulated,
   giving sum=1.0 for [1..8]. Fixed to a plain 0..nblocks loop per lane.

## Verification

`python3 harness/test_phase2.py mojo reduction` → PASS (2 cases: [1..8]
→ 36.0 exact; 1,000,003 random [0,1000] values vs host fp64 sum at
1.1e-9 relative — the 256-lane tree is fp32-clean).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies (no bench loop); the two-kernel tree at
4M would stream the input once (~232 GB/s) with a second tiny launch
for the 256-value fold.

## Teaching pass

- No float atomics in Mojo 1.2's max.gpu pointer path — reductions need
  explicit two-kernel trees or host-side folds. (The max graph API may
  expose them; this driver-path style does not.)
- When a cross-thread reduction has no atomic/smem path, give each lane
  a private slot and let the HOST do the last tiny fold — correctness
  first, and the extra launch is microseconds.
- The `b = lane` vs `b = 0` bug class: when translating a strided
  pattern to a per-lane column scan, the start index changes — caught
  by the [1..8]→36 exact case.
