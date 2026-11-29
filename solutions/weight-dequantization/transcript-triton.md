# weight-dequantization — Triton transcript

## Goal

LeetGPU #64 (medium), phase 2, Triton path: `Y = X · S_expanded` where
S tiles (TILE_SIZE²) expand over (M, N) — element (i, j) scales by
S[i//T, j//T]. atol=rtol=1e-5. Perf 8192², T=128.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per (BM, BN) tile: per-row/col scale gather via integer
division (`sr = rm // T`, `sc = rn // T`) from the tiny S (L1-resident),
one multiply, one store. Odd M/N edges handled by the tile masks.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton weight-dequantization` → PASS (5
cases: 256²/T=128, 2×2/T=1, odd 517×307/T=64, ragged 1000×777/T=100,
8192²/T=128, 1e-5 vs repeat_interleave reference).

## Benchmarks (GB10, sm_121; 8192² fp32, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BM64×BN64 | 2.555 ms | 210 GB/s |
| pytorch repeat_interleave — kept | 7.191 ms | 75 GB/s |
| CUDA (phase-1) | — | ~230 GB/s |

210 GB/s — at the streaming peak (2 in + 1 out); the scale gather is
free (S fits L1).

## Teaching pass

- repeat_interleave materializes the FULL expanded scale matrix (128×
  S's size) — 75 GB/s vs the gather-on-the-fly kernel's 210.
- Integer-division scale indexing costs nothing when S is cache-
  resident; no need for tile-constant special cases even though
  BM | T would allow them.
