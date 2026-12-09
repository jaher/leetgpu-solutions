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

## Round-21 tensor pass (2026-12-09)

The round-18-family re-adjudication: the base GEMM (34.4 GFLOP, 96% of the
FLOPs) is exactly the dense-GEMM shape the matrix-multiplication/muon
machinery covers; the fp32-accumulation objection dissolves at 3xTF32 (the
same split that shipped muon-optimizer and fused-layernorm-linear-gelu).

**Tolerance gate FIRST** (/tmp/mlora21/probe_tol.cpp, double reference, bar
2e-3 + 2e-3·|ref|, K=N=4096, 600 cells × 5 seeds): plain tf32 23-39/600
cells BAD (worst err/bar 0.02-0.82) — OUT. 3xTF32 (hi/lo split, corrections
merged once per k-block): **0 bad cells every seed, worst err/bar 0.0001-0.0002**
— the fp32-seq control itself measures 0.0003-0.0017. The dropped Al·Bl term
is a fixed 2^-22-relative floor that cannot sum constructively over K.

**Shipped**: 128×128-tile 3xTF32 mma.sync m16n8k8 base GEMM (the
muon-optimizer pattern: 2-stage cp.async pipeline, XOR-swizzled A, +8-padded
B, Hilbert tile rasterization, zero-padded exact edge strips) + the two LoRA
GEMVs unchanged (rank-16 gather — mma-inexpressible) + z workspace cached
grow-on-demand (the round-09 NEGLIGIBLE verdict was measured at the 4.29 ms
wall). Gate T ≥ 128 && N ≥ 128 && K ≥ 32; the whole harness edge suite
(3×2×2, 4×8×6, 8×32×16, 7×17×13) keeps the exact fp32 CUDA-core path.

**Measurements** (best of 5 under flock, nvcc -O2 -arch=sm_121):
- per-kernel split: base regblock 3.737 ms, lora1 0.160 ms, lora2 0.094 ms
  (the LoRA pair is 0.25 ms of the wall — a GEMV-shaped floor, not worth
  further chasing).
- whole solve: **4.291 → 3.226 ms (−24.8%), base GEMM 8.01 → 10.65 TF
  (1.33x)**. The tensor base itself runs ~2.97 ms ≈ 11.6 TF — right at the
  M=1024-row class ceiling (matrix-multiplication measured 7.34 TF at
  1024³ standalone; 8 row-tiles × 32 col-tiles = 5.3 waves on 48 SMs),
  staging-bound like every 3xTF32 kernel on this box (dense ceiling 13.4 TF).
- harness 5/5 PASS ×3 runs (statement example, all-base, R=64 one adapter,
  odd K/N mixed, perf shape); multiarch OK (sm_90/sm_100 keep the CUDA-core
  path); triton/pytorch PASS (mojo: pre-existing platform gap — no
  /tmp/p2env/bin/mojo binary on this host).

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
