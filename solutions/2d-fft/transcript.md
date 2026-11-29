# 2D FFT — transcript

## Goal
2D DFT of an M×N complex fp32 signal (interleaved re/im, row-major) via the row-column
decomposition. M, N up to 4096; perf shape 2048×2048 (32 MB). No cuFFT — hand-rolled.

## Design (shipped)
Four passes, all coalesced:

1. **Row FFT** — one block per row; the length-L transform lives in smem (float2×4096
   max = 32 KB): coalesced load, in-place bit-reversal swap, log2(L) radix-2 DIT
   butterfly stages with `__sincosf` twiddles, coalesced store. Threads stride the
   stage's butterflies; `__syncthreads` between stages.
2. **32×32-tile smem transpose** (tile padded to [33] columns against bank conflicts;
   each thread covers 4 tile rows since blockDim = 32×8).
3. Row FFT again on the transposed data (columns of the first pass).
4. Transpose back.

Non-power-of-two sizes fall back to a naive DFT path (separate in/out buffers,
transposed middle pass) — correctness only.

## Development (failures and fixes)
- **Naive fallback aliasing.** The first fallback read and wrote the same buffer
  (`fft_naive_kernel<<<>>>(spectrum, spectrum, ...)`) — other threads' inputs get
  overwritten mid-flight. Fixed with separate buffers.
- **Transpose tile coverage (8×16 failure).** blockDim was 32×8 but the tile math
  assumed 32×32: only 8 of every 32 tile rows were ever loaded/stored. The 8×16 spec
  case failed with half the output zeros. Fixed by having each thread cover 4 tile
  rows (`threadIdx.y + 8*k`).
- **Double-transpose identity (2×2 example failure).** With the coverage fixed, the
  statement's own example broke (DC = 2 instead of 1): the store read
  `tile[tx][ty]` from a load that wrote `tile[ty][tx]` *while also flipping the
  global coordinates* — the two flips cancel and the "transpose" became an identity,
  so the second row-FFT ran along the wrong axis (columns never rotated into rows).
  Stepped the 2×2 pipeline stage by stage to isolate: copy ✓, row FFT ✓, "transpose"
  = identity ✗. Fix: read back the SAME smem cell the load wrote and let only the
  global coordinates flip. Lesson recorded: in a tiled transpose, flip exactly ONE of
  {smem index, global index}, never both.

## Verification
- `./harness/test.sh 2d-fft` → **PASS**: statement impulse example (exact), 4×4, 8×16,
  64×32, 256×256, perf shape 2048×2048 — all against a double-precision CPU radix-2
  reference (row-then-column), tolerance scaled with size (`__sincosf` float error on
  both sides).
- Row-FFT kernel additionally verified standalone vs a naive CPU DFT (8×16, 0/128
  mismatches) while debugging.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral: smem butterflies +
  transpose).

## Benchmarks (GB10, 2026-11-29, M=N=2048, best of 5)
- **2.90 ms** end-to-end for the full 2D DFT: two 2048-point FFT passes over 2048
  rows each (32 MB read+write per pass) plus two 32 MB transposes — ~128 MB total
  traffic ≈ 44 GB/s effective, compute-bound in the butterfly stages (11 stages ×
  1024 butterflies per row, twiddle `__sincosf` per butterfly).
- **Checklist**: coalescing ✓ (both directions via transpose); smem ✓ (32 KB FFT
  workspace, padded tile); warp shuffles — evaluated: a warp-shuffle FFT (all 32
  lanes cooperating per butterfly) was considered, but the smem form already hides
  the cross-thread exchange cleanly and the kernel is not sync-bound at 2.9 ms;
  tensor cores/cp.async — NA (no dense matmul structure at radix-2).

## Teaching pass
- Row-column FFT needs coalescing in both orientations, and the cheapest fix is two
  smem-tile transposes around a second row pass — the transposes cost ~1/3 of the
  total runtime and buy full coalescing on both axes.
- The classic radix-2 in-smem FFT: bit-reverse in place, then log2(L) stages where
  each thread owns butterflies `i` with `(i & (len-1)) < half`. Keep the twiddle
  computation per butterfly (`__sincosf`) — precomputing 2048 twiddles costs a global
  round-trip for no measured win at this size.
- Transpose-kernel index discipline: the load writes `tile[ty][tx] = in[y*N+x]`; the
  store writes `out[y*M+x] = tile[ty][tx]` with the *global* (y,x) flipped. Reading
  `tile[tx][ty]` at the store double-flips and silently turns the kernel into a
  copy — a bug that only shows on non-symmetric inputs, so tiny symmetric-looking
  test cases (2×2 impulse) are exactly what catches it.
