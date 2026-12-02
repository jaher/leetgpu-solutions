# Multi-LoRA batched linear — transcript

## Goal
y = xW + scale·(x A_a) B_a per token; adapter ids are per-token and ungrouped (−1 →
base only). Perf shape T=1024, K=N=4096, R=16, L=8: base GEMM 34.4 GFLOP dominates,
LoRA path is O(T·K·R + T·R·N) ≈ 0.4 GFLOP.

## Design (shipped)
Three kernels:

1. **base** — the regblock SGEMM (64×64 tile, 4×4 register micro-tile, padded smem)
   writes y = xW for every token: the dense part that dominates runtime.
2. **lora1** — one thread per (token, r): `z[t][r] = Σ_k x[t][k]·A[a_t][k][r]`; the
   adapter id is read per token inside the kernel (no sorting/grouping needed —
   tokens are ungrouped by design). a = −1 writes z = 0.
3. **lora2** — one thread per (token, n): `y[t][n] += scale·Σ_r z[t][r]·B[a_t][r][n]`;
   skips a = −1 (y already correct from the base pass). Safe as read-modify-write
   because the base GEMM fully wrote y first.

## Development (failures and fixes)
- No correctness failures — spec passed on the first run (statement example
  hand-checked, all-base, R=64 single-adapter, odd K/N with mixed adapters, perf shape).
- Design notes: an alternative fuses the LoRA term into the base epilogue with z
  staged in smem per token-tile, saving the y read-modify-write (128 MB) — deferred:
  at 5.4 TFLOPS the base GEMM dominates and the RMW adds ~0.6 ms of the 6.4.

## Verification
- `./harness/test.sh multi-lora-batched-linear` → **PASS**: statement example
  (hand-checked: token 0 adapter 0 → 1.5/2.5, token 1 adapter 1 → 5/2, token 2
  base-only → identity), all −1 ids, R=64 with one adapter, odd K/N mixed adapters,
  perf shape with a −1/adapter mix — double-precision reference, tolerance 2e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral regblock + streaming).

## Benchmarks (GB10, 2026-11-29, T=1024 K=N=4096 R=16 L=8, best of 5)
- **6.37 ms** — base GEMM at 5.39 TFLOPS effective (in line with the regblock at
  T=1024), LoRA kernels add ~0.6 ms (T·K·R gather from A strided by R, T·R·N from B
  strided by N).
- **Checklist**: regblock fp32 GEMM ✓; per-token adapter lookup ✓ (no pre-grouping);
  vectorized I/O — evaluated for the LoRA passes (A/B reads stride by R/N per
  element — f4 would need transposed layouts, not worth it for 0.6 ms); fused-epilogue
  variant — deferred with reasoning above; tensor cores — evaluated: TF32 would break
  tolerance per the challenge's fp32-accumulation requirement... actually this
  challenge says "float32 operands and accumulate in float32 or better" — same
  restriction class as #151; fp32 regblock ships.

## Teaching pass
- Multi-LoRA with ungrouped tokens is a base-GEMM problem plus a gather: never sort
  tokens by adapter — the per-token id lookup costs one load, and the base GEMM stays
  perfectly dense regardless of the adapter mix.
- The LoRA low-rank path (R=16) is 1% of the FLOPs but a separate memory-shaped
  problem: A is read strided (K rows × R), B strided (R rows × N). Layout, not
  compute, is its constraint — which is why the two-pass z decomposition (materialize
  z = xA once per token) beats per-output-token recomputation.

## M02 sweep (2026-12-02)

float4 global loads + k-fast per thread on both staging sides (the old
m/n-fast index order read consecutive threads at stride K/N — uncoalesced):
bench measures **4.49-4.60 ms (base GEMM 7.5-7.7 TFLOPS) vs the recorded
6.37 ms / 5.39 TFLOPS baseline — 1.4x**. KEPT: suite green, real measured
win. First attempt had the B-side mapping wrong (float4 along gn belongs to
ONE gk row — four consecutive smem columns, not four k-rows); the edge
suite's r64 case caught it (127 bad outputs).
