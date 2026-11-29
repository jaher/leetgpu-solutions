# token-embedding-layer — Triton transcript

## Goal

LeetGPU #106 (medium), phase 2, Triton path: embedding lookup (token +
position rows), sum, LayerNorm over D (biased var), gamma/beta affine.
Shapes (B, T, V, P, D) up to 32/512/30000/2048/768. atol=rtol=1e-4.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per (b, t) row: decodes b/t from the flat row id, gathers
the token and position D-rows (two coalesced D-wide loads), computes
mean and biased var via `tl.sum` over the row, normalizes with rsqrt,
applies the affine, stores. BLOCK is the next pow2 ≥ D (768 → 1024);
D runtime with a masked tail.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton token-embedding-layer` → PASS (6
cases: 2×4, 1×1, 8×64, odd 3×17/100/33/48, 5×100/1000/255/192, and the
32×512 perf shape, 1e-4 vs the reference chain).

## Benchmarks (GB10, sm_121; B=32, T=512, D=768, 20-run mean)

| variant | time |
|---|---|
| triton row-per-program | 0.431 ms |
| pytorch gather + LN chain | 3.431 ms |

The fused gather+LN kernel is 8× the eager chain (which materializes
the summed (B, T, D) tensor plus mean/var/normalized intermediates).

## Teaching pass

- Embedding+LayerNorm in one kernel per row: the gather rows stay in
  registers for both the statistics and the normalize pass — the eager
  chain's extra materializations vanish.
- `row // T` / `row % T` decodes the (b, t) pair from a flat program id
  — one grid dimension.
- Biased variance (`unbiased=False`) matches the reference; the /D
  divisor (not /(D−1)) matters at 1e-4.
