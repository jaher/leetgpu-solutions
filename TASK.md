# LeetGPU — solve all 125 challenges

Repo: `~/leetgpu-solutions` (GitHub: jaher/leetgpu-solutions, public).
Work in `/workspace` (this repo). You run on DGX 1, inside a container with
the GB10 GPU passed through and the host CUDA 13.0 toolkit mounted read-only.

## Environment (already set up — verify before starting)

- `nvcc` is at `/usr/local/cuda/bin/nvcc` (already on PATH) — CUDA 13.0.
- GPU: NVIDIA GB10, arch `sm_121`. Compile with `-arch=sm_121`.
- Verify first: `nvidia-smi -L` must show the GB10, and `nvcc --version` must
  print CUDA 13.0. If either fails, STOP and say so — do not fake verification.
- LeetGPU's own evaluation runs on their hardware. Local GB10 verification is
  our gate; note any arch-specific assumptions (sm_121) in each solution's notes.

## The task

Solve ALL 125 LeetGPU challenges (https://leetgpu.com/challenges), in order
Easy -> Medium -> Hard:

- Easy (20): Vector Addition, Matrix Multiplication, Matrix Transpose,
  Color Inversion, Matrix Addition, 1D Convolution, Reverse Array, ReLU,
  Leaky ReLU, Rainbow Table, Matrix Copy, Simple Inference, SiLU, SwiGLU,
  Value Clipping, Interleave Arrays, GEGLU, RGB to Grayscale, Sigmoid, GELU.
- Medium (92): incl. MoE Expert Weight Gradient, Muon Optimizer, Reduction,
  Softmax, Softmax Attention, 2D/3D Convolution, GEMM, Top K, Batched MatMul,
  INT8 Quantized MatMul, OLS, Logistic Regression, Monte Carlo, Batch Norm,
  RMS Norm, attention variants, Paged KV-Cache Attention, Speculative Decoding,
  MoE Top-K Gating, Fused AdamW, and the rest of the list.
- Hard (13): Fused Mamba-2 SSD Scan, Fused RoPE Causal Attention, Softcapped
  Sliding Window Attention, Multi-Head Attention, Multi-Agent Simulation,
  Sorting, K-Means, Cross-Attention, Radix Sort, FFT, BFS Shortest Path,
  Causal Self-Attention, Linear Self-Attention.

Fetch the exact spec for each problem yourself from the site
(https://leetgpu.com/challenges) and/or the LeetGPU public GitHub repo linked
from the site (clone it read-only for specs/harness if useful — never push to it).
Do not trust the summary list above for details; the live spec is authoritative.

## Repo layout

- `solutions/<problem-slug>/solution.cu` — one directory per problem, plus a
  small `README.md` or notes file per problem when the approach needs explaining.
- `harness/` — a shared local test harness (build + correctness check against a
  reference implementation, runnable per problem, e.g. `make test-<slug>` or a
  single script taking the slug).
- `README.md` (repo root) — progress table: problem, difficulty, status
  (pending / done-verified), verified-on-GB10. Keep it updated as you go.
- `tests/run_exercise.sh <slug>` — per-exercise end-to-end verification
  (added Nov 29, 2026, user directive "they should be part of a test suite
  per exercise"): ONE command proves an exercise in every language it is
  implemented in. Runs the CUDA bar (harness/test.sh, the source of truth)
  plus harness/test_phase2.py for each phase-2 language with a solution
  file; prints `PASS <slug> (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)`
  or `PASS <slug> (cuda-only)`. Requires the phase-2 venv (torch) for
  phase-2 exercises — pick it with P2ENV=<python> or run INSIDE the
  container (/tmp/p2env/bin/python); the runner fails loudly when torch
  is missing rather than silently passing.
- `tests/run_all_exercises.sh [slug...]` — the same check across every
  solved exercise, one line each + a summary; nonzero exit on any failure.

## Rules

- Each solution MUST compile with nvcc and pass a local correctness check
  against a reference implementation on the GB10 before it counts as done.
- Never commit broken or unverified code.
- Commit per problem (or small batches of related problems) with clear messages
  (e.g. `Solve vector-addition (easy): verified on GB10, sm_121`).
- Push regularly; a host-side watch pushes commits for you (you cannot push
  from inside the container). If `git push` fails from your side, just keep
  committing — the watch handles the push.
- Work through the list continuously, Easy first. No need to ask before moving
  to the next problem.
- If a problem cannot be verified locally (missing feature, toolchain limit),
  mark it blocked in the progress table with the reason and move on — do not
  stall the whole list on one problem.
- Never touch any other repo, and never push to any repo other than this one.

## Start

1. Read this file, then fetch the challenge list from the site.
2. Set up the repo layout above (harness + root README progress table).
3. Solve the first Easy problems with local nvcc verification, commit them.

## B200 target (added Nov 28, 2026 — user direction)

- LeetGPU evaluates submissions on a Tesla T4 by default, but the user plans to
  submit on a **B200** (LeetGPU Pro, $6.99/month, includes H100/H200/B200).
  Work every solution towards running on a B200.
- Every solution must ALSO compile cleanly for **sm_100 (B200, Blackwell,
  180 GB HBM3e)** in addition to sm_121 (GB10). There is no B200 hardware here,
  so the sm_100 check is compile-only (nvcc -arch=sm_100); runtime correctness
  verification stays on the GB10 as before.
- Keep kernels portable across Blackwell (sm_100 / sm_120 / sm_121): do not use
  sm_121-only constructs or features that do not exist on sm_100.
- Record B200 status in the root README progress table per problem
  (e.g. a B200 build column: compile-verified sm_100).
- Apply this to new solutions going forward AND backfill the ones already
  solved (re-check each compiles for sm_100; fix any that do not).
- Do NOT submit anything to LeetGPU and do NOT buy Pro — the user decides
  that separately. This task is preparation only.

## Multi-arch target (added Nov 28, 2026 — supersedes the B200-only section above)

- Solutions must work on **H100, H200, and B200** — not just B200.
- Targets: H100 (sm_90, Hopper), H200 (sm_90, Hopper), B200 (sm_100,
  Blackwell), plus the local GB10 (sm_121, Blackwell) used for runtime
  verification.
- For EACH architecture, use ALL optimizations that architecture offers —
  no lowest-common-denominator kernel. Per-arch code paths (compile-time
  dispatch on __CUDA_ARCH__ or separate variants), each arch getting its
  best kernel:
  - sm_90 (Hopper): WGMMA, TMA, async copies, cluster/distributed shared
    memory, and everything else Hopper provides.
  - sm_100 (Blackwell): 5th-gen tensor cores, TMA, cluster multicast, and
    everything else Blackwell provides.
  - sm_121 (GB10): the GB10 Blackwell feature set, as already done.
- The no-exceptions performance bar applies PER ARCHITECTURE: every problem
  gets full technique exploration and per-variant benchmarking on each target
  arch, including trivial problems.
- Verification: compile-check sm_90 and sm_100 (no H100/H200/B200 hardware
  here, so those are compile-only); runtime correctness + benchmarking on
  the GB10 (sm_121) as before. Record per-arch status in the root README
  progress table (columns: GB10 runtime, sm_90 build, sm_100 build).
- Still do NOT submit anything to LeetGPU and do NOT buy Pro — the user
  decides that separately. This task is preparation only.

## Maximize per architecture, separately (added Nov 28, 2026 — user direction)

- Each architecture gets its OWN separately-maximized variant: sm_90, sm_100,
  sm_121 each tuned to the max independently. Do not share tuning compromises
  across arches — tile sizes, pipeline depths, block sizes, occupancy targets,
  swizzle patterns, epilogues are all chosen per arch.
- A variant that is fastest on one arch must not be held back because it does
  not fit another arch. Keep the implementations separate (separate kernels /
  variants per arch, selected by __CUDA_ARCH__ dispatch), not one kernel with
  small #if tweaks.
- Benchmark each variant on its own terms; the no-exceptions bar applies per
  arch per problem, including trivial problems.
- Measurement reality: only the GB10 (sm_121) variant can be runtime-measured
  here. sm_90 / sm_100 variants are compile-verified and tuned from first
  principles (OPTIMIZATION_TRICKS.md, CUTLASS patterns, published configs);
  real H100/B200 numbers come only from LeetGPU submission, which the user
  decides separately. Record per-arch status honestly in the README table
  (measured on GB10 vs compile-only for sm_90/sm_100).
