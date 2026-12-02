# MoE expert weight gradient — transcript

## Goal
dW[g] = X[s:e]ᵀ × dY[s:e] for G contiguous token groups (ragged reduction dim = tokens
per expert; empty groups → zeros). dW arrives un-initialized. fp32 operands mandated.
Perf shape G=64, M_total=32768, K=1024, N=512 (34.4 GFLOP, 128 MB dW written).

## Design (shipped)
One block per (group, 64×64 output tile) — grid (N/64, K/64, G) — running the proven
fp32 regblock SGEMM with the transpose folded into staging:

- As[m][k] = X[s+m0+m][k0+k]: the Aᵀ tile's FIRST index is the reduction dim (tokens
  within the group), 16 tokens per k0 tile;
- Bs[m][n] = dY[s+m0+m][n0+n]: same ragged token index;
- the group's row count comes from `group_offsets[g]` read per block; empty groups
  return immediately.
- A zero-fill kernel first covers ALL of dW (uninitialized buffer + empty groups),
  then the GEMM tiles overwrite the non-empty groups.

## Development (failures and fixes)
- **Aᵀ staging index roles swapped.** The first cut staged `As[k][m] = X[s+m][k]` with
  k in the first (reduction) index — inverting which dimension the MMA reduces over.
  The example failed with `dW[0] = X·dYᵀ`-shaped garbage (got 5 want 7: the products
  paired the wrong X column with each dY row). Fix: As[m][k]/Bs[m][n] with m = token
  (reduction) index first; the regblock's `ar[i] = As[kk][ty·RT+i]` then reads k-values
  for the output row as intended.
- Zero-fill-first order guarantees every element written (spec requirement) at the
  cost of one 128 MB memset — negligible against 34 GFLOP.

## Verification
- `./harness/test.sh moe-expert-weight-gradient` → **PASS**: statement example
  (hand-checked incl. the empty middle group), mostly-empty (3 of 4 groups empty),
  one-row-per-group ×8, ragged offsets with a 70-row group (multi-tile reduction),
  odd K/N (17×13, non-multiple-of-64 tiles), perf shape — double-precision reference,
  tolerance 2e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (fp32 regblock; tensor cores banned —
  the challenge explicitly excludes TF32/FP16/BF16 operands).

## Benchmarks (GB10, 2026-11-29, G=64 M=32768 K=1024 N=512, best of 5)
- **4.24 ms** — 34.4 GFLOP at **8.11 TFLOPS**, above the plain 2048³ SGEMM's 6.32:
  the 64 groups reuse their X/dY row tiles across all 8×16 output tiles (grid.z
  re-reads the same group rows from L2), and dW's 128 MB write stream is small
  relative to the compute.
- **Checklist**: regblock fp32 GEMM ✓; padded smem ✓; grouped-launch ✓ (grid.z =
  expert, offsets read per block — no host round-trip); vectorized I/O — evaluated:
  staging reads are strided by K/N per token (transpose-in-smem), float4 blocked by
  the row-major token layout; tensor cores — banned by the challenge; a persistent-
  kernel + block-swizzle variant (M17) is the remaining idea but the kernel is
  already compute-saturated at 8.1 TFLOPS.

## Teaching pass
- Grouped GEMM with a ragged REDUCTION dimension inverts the usual tiling: the output
  tiles are fixed-size, the k-loop length varies per block. Reading the group offsets
  inside the kernel keeps the launch static — no host-side scan or dynamic grid.
- When transposing an operand into a GEMM's staging loop, write the smem tile with the
  REDUCTION index first (`As[m][k]`) — the regblock's inner loop reduces over the
  first index. Getting this backwards produces a silently-shaped-wrong product (the
  example's `5 vs 7` was the transpose error, not accumulation).
- Zero-fill-then-overwrite is the clean answer to "un-initialized output, empty
  groups": one memset covers correctness for all degenerate cases, and the GEMM only
  touches tiles that have work.

## M02 sweep (2026-12-02)

float4 global loads on both staging sides (vec gate: K%4==0 && N%4==0; four
scalar smem stores per load since the +1-padded rows break 16B store
alignment): bench measures **4.001 ms / 8.59 TFLOPS vs the recorded 4.24 ms /
8.11 TFLOPS baseline — 1.06x**. KEPT: suite green, real measured win. Loop-bound
bug caught by the edge suite on the first attempt (B-side idx bound
MBN*MBK ran the row index to 63 > MBK-1 — must be (MBN/4)*MBK).
