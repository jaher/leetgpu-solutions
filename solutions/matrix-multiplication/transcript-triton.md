# matrix-multiplication — Triton transcript

## Goal

LeetGPU #2 (easy), phase 2, Triton path: `C(M,K) = A(M,N) @ B(N,K)` fp32 on
the GB10 (sm_121) — note the upstream naming: **N is the contraction dim**,
K the output width. Perf shape 8192×6144×4096; tolerance atol=rtol=1e-4.
`solve(a, b, c, m, n, k)` fills the pre-allocated `c`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0 pip
wheel, uv CPython 3.11.18 at /tmp/p2env, capability (12,1) verified).

## Design

Classic Triton GEMM: 2D grid of BM×BN output tiles, K-loop of BK-deep
`tl.dot` calls into a fp32 accumulator, masked loads/stores for arbitrary
M/N/K. Config swept at the perf shape (below); landed on BM=64, BN=256,
BK=32, num_warps=4, num_stages=2.

## Development

**The tf32 trap**: the first version used `tl.dot(a, b, acc)` with the
default `input_precision` — which is **tf32** (10-bit mantissa inputs).
The 2×2×2 example case passed bit-exact, but every random case FAILED with
~1e-3 relative error, growing to max rel 3.4e3 (abs diff 12.2!) at the
8192×6144×4096 perf shape — a 6144-deep contraction amplifies the tf32
input truncation far past the 1e-4 tolerance. This mirrors the phase-1
finding (TF32 input truncation breaks the fp32-accumulate tolerance —
recorded there as "M27's lesson in reverse"). Fix:
`tl.dot(a, b, acc, input_precision="ieee")` — full fp32 multiply.

**Tile sweep** (perf shape, 20-run means): ieee is config-sensitive —
64×64×32: 57.0 ms; 128×128×32: 33.2 ms; 64×128×32: 30.3 ms; 64×256×32
w4 s2: **31.7 ms** (13.0 TFLOPS); w2 s2 and BN=512 configs catastrophically
spill (1.8 s). The tf32 variants of the same configs run 16.4–19.2 ms
(21–25 TFLOPS) — recorded but unusable at this tolerance.

## Verification

`python3 harness/test_phase2.py triton matrix-multiplication` → PASS
(13 cases: all upstream functional shapes 2×2×2 … 32×8×16 plus the
8192×6144×4096 perf case, atol=rtol=1e-4 against `a @ b`).

## Benchmarks (GB10, sm_121; 8192×6144×4096 fp32, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton 64×256×32 ieee w4 s2 | 31.7 ms | 13.0 TFLOPS |
| triton 128×128×32 ieee | 33.2 ms | 12.4 TFLOPS |
| triton 64×256×32 tf32 (fails tol) | 16.4 ms | 25.1 TFLOPS |
| pytorch torch.matmul (cuBLAS) | 26.9 ms | 15.4 TFLOPS |
| CUDA regblock 64×64 4×4 (phase-1) | ~24 ms (2048³=2.72 ms) | 6.3 TFLOPS at 2048³ |

cuBLAS wins at fp32 on sm_121 (tensor-core-free ieee dot costs ~2×); the
Triton ieee kernel is the best correct custom kernel found in the sweep.

## Teaching pass

- `tl.dot`'s default precision is **tf32, not ieee** — on fp32 inputs the
  10-bit-mantissa truncation silently corrupts long contractions; any
  tolerance-tight fp32 GEMM must pass `input_precision="ieee"` explicitly.
  (cuBLAS'S default fp32 path is ieee-equivalent — that's why torch.matmul
  passes where naive tl.dot fails.)
- The precision failure is shape-dependent: 2×2×2 exact, 4×4×4 at 1e-2
  rel, 8192×6144×4096 at 3.4e3 rel — always gate precision on the largest
  contraction depth, not the example case.
- `num_stages=2` beats 3/4 at BM=64/BN=256 on sm_121 (smem 122KB > 101KB
  limit at s3+; s2 fits and pipelines fine).
