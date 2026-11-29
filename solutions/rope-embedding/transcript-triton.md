# rope-embedding — Triton transcript

## Goal

LeetGPU #61 (medium), phase 2, Triton path: rotate-half RoPE,
`out = Q·cos + rot(Q)·sin` with `rot(Q) = [−Q[H:], Q[:H]]` (H = D/2),
tables (M, D) arbitrary (the perf test's "cos/sin" are random halves —
no cos(i−j) structure to exploit). atol=rtol=1e-4. Perf M=1M, D=128.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per (BM rows × BH half-columns) tile: loads x1/x2 (H apart
in the row), c1/c2, s1/s2 once, then stores BOTH halves' outputs —
5 streams amortized over 2 output halves:
`out[:, :H] = x1·c1 − x2·s1`; `out[:, H:] = x2·c2 + x1·s2`.
(These are the phase-1 fused-rope kernel's per-element formulas without
the fused staging.)

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton rope-embedding` → PASS (4 cases:
a fixed 4-wide example, 64×32, odd 517×128, and the 1M×128 perf shape,
1e-4 vs the reference cat-based formula).

## Benchmarks (GB10, sm_121; M=1M, D=128, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BM32×BH64 tile | 9.484 ms | 226 GB/s |
| pytorch half-split (2 slice writes) | 26.275 ms | 82 GB/s |
| reference cat-based | 33.863 ms | 63 GB/s |

226 GB/s across a 5-stream working set (Q, cos, sin reads + 2 output
halves) — at the practical multi-stream peak; 2.8× the half-split
torch path (which materializes 4 slice intermediates).

## Teaching pass

- rotate-half RoPE's two halves share ALL their loads — one program
  computing both halves halves the read traffic vs a per-element
  kernel over D columns.
- The cat-based reference form allocates the rotated tensor + two
  product tensors; the slice-pair algebra (x1·c1 − x2·s1 | x2·c2 +
  x1·s2) is the same math without intermediates.
- Arbitrary (M, D) tables mean NO cos(i−j) factoring — the phase-1
  fused-rope lesson applies: each row uses its own table row.
