# Muon optimizer — transcript

## Goal
One Muon update: V = momentum·Buf + G, X₀ = V/(‖V‖_F + 1e-7), five quintic
Newton–Schulz steps (a=3.4445, b=−4.7750, c=2.0315) with A = XXᵀ, B = bA + cA²,
X ← aX + BX, then output = X·√max(M,N). fp32 GEMM mandated (no TF32/fp16 operands).
Perf shape 1024×1024.

## Design (shipped)
The proven fp32 regblock SGEMM (64×64 tile, 4×4 register micro-tile, padded smem)
drives two GEMMs per step:

- Xt = Xᵀ (32×33-padded smem tile transpose, dim3(32,8) block),
- A = X·Xt (M×M Gram),
- B ← A·A (matrix square, another GEMM) then B = b·A + c·B (elementwise),
- T = B·X (GEMM), X = a·X + T (elementwise).

Setup: V streamed with per-block double sumsq partials, single-block Frobenius
reduce, in-place scale by 1/(√Σ + 1e-7). Final √max(M,N) scale, copy to output.

## Development (failures and fixes)
- **Transpose launched with a 1D block.** The tile kernel indexes threadIdx.y (like
  the 2d-fft one), but the launch passed plain `256` instead of `dim3(32, 8)`:
  threadIdx.y was 0 for every thread, tile rows 1..7 never loaded, and the output
  came out with zero columns. The 2d-fft version launched dim3(32, 8) — this copy
  dropped it. Caught by a standalone 2×3 transpose test, fixed, then re-verified
  (64×96 → 0 mismatches).
- **A² read as elementwise.** The first cut computed B = bA + c·(A∘A); Newton–Schulz
  needs the MATRIX square A·A. The elementwise version diverged to 1e24 (the quintic
  polynomial grows without the squaring's spectral contraction). The statement's
  "A^{2}" is standard NS notation — the divergence made it obvious within one run.
- Dead mm_quad kernel removed after the fix.

## Verification
- `./harness/test.sh muon-optimizer` → **PASS**: statement example (published output
  values, 1e-5), all-zero, 1e-8 magnitudes, 2×2, tall 8×3 / wide 3×8, momentum 0, and
  the 1024×1024 perf shape against a double-precision 5-step reference (O(10·M³) —
  ~1 minute CPU, one-off).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (fp32 regblock GEMM is arch-neutral;
  TF32/fp16 tensor cores are explicitly banned by the challenge).

## Benchmarks (GB10, 2026-11-29, M=N=1024, best of 5)
- **8.08 ms** for the full 5-step iteration — 21.5 GFLOP in the NS GEMMs ≈ 2.66
  TFLOPS effective (vs 6.32 TFLOPS for a pure 2048³ GEMM: the 1024-sized Gram/square
  GEMMs, the transpose, and 4 elementwise passes between GEMMs dilute efficiency).
- **Checklist**: regblock fp32 GEMM ✓; smem transpose ✓ (with the dim3(32,8) launch
  bug fixed); padded smem ✓ ([BK][X+1]); tensor cores — BANNED by the challenge
  (fp32 operands only); the A² GEMM is triangular work computed as full GEMM — a
  symmetric-triangle kernel would save ~25% of the A² flops, not attempted (the
  bounds-checked regblock handles it correctly as-is).

## Teaching pass
- Newton–Schulz's A² is a matrix product. When a spec writes polynomials in a matrix,
  the exponent means repeated matrix multiplication — the elementwise misread doesn't
  just lose accuracy, it destabilizes the iteration (spectral radius runs away).
- Reusing a proven GEMM kernel is the right move for optimizer-in-a-kernel problems:
  correctness came from the matrix-multiplication regblock verbatim; the only new
  surface (transpose) is where the bug lived — a 1D launch on a 2D-indexed kernel.
- The 5-step loop is GEMM-dominated: 3 GEMMs + 3 elementwise passes per step. Fusing
  the a·X scale into the GEMM epilogue and the A² triangle would be the next wins,
  both bounded (~20-30%) — the challenge shape keeps them modest.
