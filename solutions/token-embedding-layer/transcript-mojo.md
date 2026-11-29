# token-embedding-layer — Modular Mojo transcript

## Goal

LeetGPU #106 (medium), phase 2, Mojo path: embedding + LayerNorm on the
GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two kernels over one-block-per-(b,t)-row (256 lanes striding D):
stats (per-lane sum/sumsq into slots, host folds mean/biased-var into
per-row device buffers) and norm (re-gathers, reads THIS row's mean/
inv from the buffers — the min-p-sampling per-row-parameter rule —
normalizes, applies the affine).

## Development

Two Mojo 1.2 fixes: UInt32 id × Int arithmetic needs explicit casts
(`Int(tok) * Int(d)`); the host-buffer-typed helper function pattern
is unavailable (argument types mandatory, buffer type not importable)
— the per-case code is inlined in main() instead.

## Verification

`python3 harness/test_phase2.py mojo token-embedding-layer` → PASS (2
cases: the fixed 2×2/4×2/4 example at 1.2e-7; the odd 3×17/100/33/48
random case at 4.8e-7 — both vs fp64 host references).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.43 ms at the perf shape).

## Teaching pass

- The per-row-parameter rule (device buffers indexed by block_idx.x,
  never scalar args) applied cleanly: mean/inv buffers written host-
  side, read per-row in the norm kernel.
- E[x²] − mean² computes the biased variance in one stats pass (no
  second gather needed for a centered second moment).
- Int/UInt32 mixing at the gather index is the remaining strictness —
  cast once at the boundary (`Int(tok)`).
