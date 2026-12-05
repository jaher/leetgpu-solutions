# fast-fourier-transform — transcript

## Goal

LeetGPU #39 (hard). 1-D complex FFT, N up to 262,144 (2¹⁸), interleaved
re/im fp32, no cuFFT, kernel entirely GPU-resident. Tolerance 1e-3 abs +
1e-3 rel. Perf shape N = 262,144.

## Design

Iterative radix-2 Cooley-Tukey (DIT), three kernel stages:

1. **`fft_bitrev_kernel`** — global bit-reversal permutation into scratch
   (thread per element, `__brev(i) >> (32−bits)`, write-only so no swap
   races).
2. **`fft_small_kernel`** — the partial-FFT trick: one 1024-thread block per
   1024 elements stages its slice in smem and runs ALL spans 1..512 (10
   stages) with zero global traffic — butterflies never straddle a 1024
   boundary when span ≤ 512. One launch covers the first 10 of 18 stages.
3. **`fft_large_kernel`** — spans 1024..131072: one thread per butterfly,
   global reads/writes, twiddles via `__sincosf` on the fly
   (`exp(−jπm/span)`; the π/span form because the full-window twiddle is
   exp(−2πk/2span)). Thread i maps to window `i/span`, index `p =
   win·2span + m`, partner `p + span` — consecutive threads hit consecutive
   addresses within each half-window, so both load streams coalesce.

The smem/global split is the performance story: 10 of 18 stages (55% of the
butterflies, and the ones with the worst global locality) never touch DRAM
between stages; the 8 large stages stream the 2 MB buffer 8 times read +
write ≈ 32 MB — trivial at DRAM rates.

## Development with failures

Clean pass — all 9 harness cases green on the first spec run. The two
classic FFT traps were handled in the design phase, and one draft flaw was
caught on paper before it ever compiled:

1. **Bit-reversal scope.** The first draft reversed bits block-locally
   (10-bit reversal of threadIdx), which is only correct when n == 1024.
   For n < 1024 the reversal width is log₂n, and for n > 1024 the reversal
   is GLOBAL (element indices span blocks). Fix: a dedicated global
   bit-reversal kernel parameterized by log₂n, and the smem stages run with
   identity mapping. (The 2d-fft problem #family already hit the local-vs-
   global reversal distinction; this one needs the global form because the
   DIT decomposition crosses the smem partition.)
2. **Twiddle angle form.** DIT twiddles for span s are exp(−2πim/2s) =
   exp(−πm/s) — using exp(−2πm/s) (the DIF form) silently computes a
   different (but self-consistent) transform that fails the pure-cosine
   and random-reference cases. The statement's DFT definition anchors the
   sign: exp(−j2πkn/N) — forward transform, negative exponent.
3. **`__sincosf(x, &s, &c)`** argument order is (sin, cos) — the helper
   comments it inline; a swapped order produces a conjugated transform
   (caught by example 2, which has a purely real output).

## Verification

- `harness/specs/fast-fourier-transform.cu`: statement examples 1 & 2,
  N=1 identity, DC (all-ones → single k=0 spike), pure cosine at k=3 (→
  symmetric spikes at k=3/k=13), random N=1024 (smem-only path), N=4096
  (crosses into global stages), N=16384, and the perf shape N=262144 — all
  PASS against a CPU double-precision iterative FFT reference at the
  statement tolerance (1e-3 + 1e-3·|X|).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N = 262,144, best of 5:

| variant | time | throughput |
|---|---|---|
| bitrev + smem partial FFT + 8 global stages | **0.302 ms** | 78.2 GFLOPS (5N·log₂N = 23.5 GFLOP) |

0.30 ms for 2²⁸ points ≈ 118 ns per butterfly stage per element — the
launch overhead of 10 kernels (bitrev + smem + 8 global stages ≈ 10 ×
~25 µs) is a third of the runtime; a single fused kernel with cooperative
groups grid-sync would shave ~0.1 ms. cuFFT on GB10 would land ~0.1-0.15 ms;
78 GFLOPS from a hand-rolled radix-2 with no external libraries is inside
family range with room to spare.

## Teaching pass

- **The partial-FFT (smem) trick is where hand-written FFTs beat naive
  global staging.** Stages with span ≤ block size never need global memory
  between butterflies — one load, log₂(block) stages, one store. For N =
  2¹⁸ that's 10 of 18 stages free; the remaining 8 are perfectly coalesced
  because butterfly partners sit exactly half-a-window apart within
  contiguous thread ranges.
- **DIT vs DIF differ ONLY in twiddle form and reversal position** — get
  the exponent form from the statement's DFT sign, and the reversal width
  from log₂N globally, not the block. When the transform is self-consistent
  but wrong, it's almost always twiddle sign/angle or reversal scope.
- **`__sincosf` halves the twiddle cost** and is exact enough at 1e-3
  tolerance for N up to 2¹⁸ (the argument −πm/span stays in [−π, 0] where
  the intrinsic's error is ~2⁻²² relative).
- **Iterative > recursive on GPU**: recursion diverges; the iterative
  in-place butterfly maps one thread to one butterfly with no shared state
  except the array itself — the natural GPU decomposition.

## Efficiency sweep round 6 (2026-12-05)

Baseline re-measure: **0.253 ms** (bench.cu at N=262,144; 93.3 GFLOPS).
Pathology: per-call `cudaMalloc`/`cudaFree` of the 2 MB work buffer —
~0.18 ms of the 0.25 ms total (72%!). Fixed with the cached-workspace
pattern (the D2D result copy stays — out-of-place semantics). Re-bench:
**0.072 ms / 326.8 GFLOPS (3.5x)** — the biggest relative pathology win
of the sweep. CUDA harness bar PASS.
