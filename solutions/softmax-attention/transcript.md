
## FlashAttention rewrite + one-file-per-arch layout (CUDA-for-LLMs audit 2026-11-29)

- **Before**: 3-kernel naive — materialize M×N scores (one thread per score), per-row
  softmax (one thread per row, 3 serial passes over the row), P·V (one thread per output).
- **After** (`solution_sm121.cu`, GB10 path): FlashAttention structure, no M×N:
  - one warp per query row; lane l owns key n0+l (each lane dots its OWN key fully —
    zero cross-lane traffic per key);
  - K/V tiles (32 keys) staged through shared memory, float4 loads;
  - per-lane online softmax (m, L, acc) with exp-rescale;
  - 5-round butterfly merge folds (m, L, acc) across lanes at the end, rescaling
    acc/L as the max moves;
  - scalar fallback kernel for d % 4 != 0 (d=5 spec case).
- **Development failures (real iterations)**:
  1. First structure used a full-mask `__shfl_down_sync` inside `if (k_idx < kn)` —
     diverged warp, kernel hang. Fixed by clamping the key index so all lanes converge
     (score −inf for invalid keys).
  2. Still wrong results: the warp reduction summed the per-lane dots — a category error
     (each lane had a complete dot of a *different* key; summing them is meaningless).
     Fix: drop per-key reduction entirely; keep per-lane online state and merge once
     with a butterfly that carries (m, L, acc) jointly with exp-rescaling.
  3. Misaligned address on the d=5 spec case: float4 path requires d % 4 == 0 → added
     the scalar fallback.
- **Bench** (GB10, M=512 N=256 d=128, 200 iters, cross-checked old vs new: maxdiff 9.8e-9):
  - old: **0.434 ms**
  - new: **0.224 ms** — **1.94x**, and 512 KB of M×N scratch no longer allocated.
- **Per-arch files**: `solution_sm121.cu` is this kernel. `solution_sm90.cu`/`solution_sm100.cu`
  follow in the per-arch backfill; note for the tensor-core question: wgmma/tcgen05 have no
  fp32×fp32 mode (tf32 inputs only, ~1e-3 relative input error breaks the 1e-4 tolerance at
  d=128), so the fp32 attention variants stay CUDA-core on every arch — tensor cores are
  applied in the fp16/tf32 GEMM family instead.
- `solution.cu` is now a one-line `#include "solution_sm121.cu"` forwarder (harness compiles
  it with -arch=sm_121; no arch macros anywhere).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: rows have stride d, so d % 4 != 0 misaligns every
float4 q/K/V load, smem stage and O store. The scalar kernel covers
d % 4 != 0; the perf shape d=128 always takes the float4 path. Harness
PASS.
