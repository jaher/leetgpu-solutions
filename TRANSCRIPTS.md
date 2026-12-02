# TRANSCRIPTS.md — per-solution solve transcripts (user requirement, 2026-11-28)

Every solution ships a transcript of how it was solved, in the same commit as
the code. This applies to ALL phases: CUDA now, and Triton / PyTorch / Modular
Mojo in phase 2. Standard borrowed from the OverTheWire wargame repo
(~/overthewire-solutions-work/CLAUDE.md, Rules 7 and 9) — the point is that a
reader who has NEVER seen the session can follow the full development process
and reproduce the solution from scratch.

## Layout

- `solutions/<slug>/transcript.md` — the CUDA solve transcript.
- Phase 2 (same naming pattern): `transcript-triton.md`,
  `transcript-pytorch.md`, `transcript-mojo.md` next to the
  `triton.py` / `pytorch.py` / `mojo.py` files.

## Required structure (every transcript)

1. **Goal.** Restate the challenge's I/O contract in plain words (what the
   kernel receives, what it must produce, constraints like N's shape, dtypes,
   out-of-place vs in-place). Cite the challenge id.
2. **Design.** The approach and WHY it: thread/block layout, memory layout
   (coalescing, shared memory, vectorization), numerical choices, edge cases
   (odd sizes, empty inputs, boundary elements), and any alternative that was
   considered and rejected (one line each is enough).
3. **Development.** The real sequence of work: the actual commands run
   (build, run, test) and their real outputs, INCLUDING the iterations that
   failed. If the first kernel was wrong or slow, the transcript shows that
   bug, how it was found (which test case, which output), and the fix. No
   transcript may show only the final passing attempt — the development
   process itself is the deliverable (OTW Rule 9: show the whole process,
   step by step, not a jump from blank page to working code).
4. **Verification.** The exact harness command and its real output (the PASS
   line / tolerance result). Note the arch (sm_121, GB10) and toolchain
   (nvcc 13.0 / triton version / torch version / mojo version).
5. **Teaching pass.** Close with a short "why it works" section: what each
   key line of the final solution does, what a reader should notice. This is
   the part that makes the transcript educational rather than a log.

## Ground rules

- Real outputs only — same fidelity bar as OTW: no fabricated, elided, or
  "cleaned up" output. Quoting long outputs verbatim is fine; summarizing
  them with `…` in a transcript is NOT (the transcript is the record).
- If a problem was solved in a few minutes with no iterations, the
  Development section is short — that's allowed, but the section still exists
  and shows the real build+test run.
- Blocked problems get a transcript too: what was tried, what evidence shows
  the blocker, what would reopen it (the "unreachable is a hypothesis" bar).
- The transcript goes in the SAME commit as the solution it documents.
  A solution without its transcript is not done.
- Backfill: the easy problems already solved before this convention exists
  get their transcripts written now, from the session's real history (build
  logs, git diff, harness output). They may be reconstructed where the live
  pane no longer holds the output — but never invented: mark a section
  "reconstructed from <source>" when it is.

## Deep optimization pass (audit 2026-11-30, ongoing)

Committed rounds so far (all spec-verified before landing):
- 2d-convolution 6.4x CUDA; Triton/PyTorch/Mojo re-optimized (403cbca)
- 2d-max-pooling audited at the L2 floor (df5629c)
- 3d-convolution 3.5x CUDA, Triton 6.5x, Mojo tiled (1f538c1)
- 2d-fft CUDA 2.1x (workspace cache), Triton 70x (c3797e5)
- 2d-subarray-sum 15% (int4 unaligned spans) + PyTorch int32 4x (cbb7489, 1da63b5)
- attention-with-sinks __ldg + fp32 across languages (b66dcb9)
- fp32 sweep: 39 problems' Triton/PyTorch converted where spec tolerance
  admits (a86611d); Mojo device-kernel fp32 sweep (56c6b07)
- multi-head-attention audited — wide-head two-pass stands (4806d78)
- gemm verified at 22-28 TFLOPS (pipelined WMMA path already shipped)

Mojo fp32 ledger COMPLETE (e5d7d4e): all 17 files converted and spec-verified —
4 surgical (b1e3112), 12 via the copy-graph converter (device fp64 intermediates
and their host staging partners swap together; decode helpers convert with the
kernels since their values are exact in fp32; host references stay fp64), plus
llama-block.

Deep-opt rounds landed 2026-12-01:
- paged-attention 8.6x CUDA two-kernel weight cache (b9a73a9)
- causal-attention 3.7x (8.19->2.235 ms): tf32 WMMA QK, softmax fused into
  PV staging via row-lse, coalesced PV staging, cached workspace (ffff6cb)
- matrix-multiplication 1.55x + per-arch 3xTF32 variants (5205748): sm121 raw
  mma.sync 44.2 ms / 9.33 TFLOPS; sm90/sm100 WMMA tf32 BK=32 compile-verified.
  Standing rule T52 recorded; toolchain walls probed (raw tf32 mma.sync PTX
  rejected on sm_90; tcgen05 rejected on sm_100a; WGMMA rejected on sm_90).
- Docs: T51 (quantized problems use ALL low-precision techniques) + T52
  (split-precision recovery) + PERFORMANCE.md standing rules (2a53f71).
- TECHNIQUE_COVERAGE.md generator now follows #includes so per-arch forwarders
  are scanned.

Standing rules in force (2026-11-30 voice call): launch minimization / kernel
fusion / persistent kernels wherever beneficial (benchmarked); quantized-by-
design problems use ALL applicable low-precision techniques; PyTorch gets
compile/autotune/precision levers (no TensorFlow anywhere); Triton gets
@triton.autotune per-arch config sets; every problem gets a real per-arch
implementation or a recorded evaluation of why the shared kernel stands.

Matmul cuBLAS gap-closing (2026-12-01, HIGH PRIORITY queue): rounds 1-2 took
the perf shape 43.74 -> 30.9-31.6 ms / 13.0-13.4 TFLOPS (cuBLAS 24.28 /
16.98; ratio 0.56x -> 0.78x). Landed: 16B cp.async staging, XOR A-tile
swizzle, f-independent A hoist, split-K + per-shape picker (1024^3 6.4 ->
7.34 TFLOPS), 3-stage pipeline. Rejected with numbers: L2 block swizzle,
4-stage BK=16, A-split register hoist, larger tiles (> 99 KB smem cap).
Docs: T53-T59 (cuBLAS family + bulk+tail) and T60-T106 (report mining, incl.
Rubin-only entries marked not-for-target) landed; leaky-relu T59 conversion
committed. fp8-block-scaled-gemm T51 evaluation: e4m3 mma path rejected on
the GB10 QMMA write-back hazard (nondeterministic stale accumulator reads,
measured); fp32-LUT kernel stands.
- matrix-multiplication rounds 3-4 (877e7d3, d0b6340): FFMA single-pass
kernel (28.6 -> 27.5 ms, 15.0 TFLOPS = 38% of FFMA peak; ratio to cuBLAS
0.88x on the perf shape) is now the default (MM_TF32=1 keeps 3xTF32);
LDS.128 B reads, A-fragment hoist, split-K+picker. Warp-spec analysis:
blocked by tile arithmetic (true split forces BN=96, +34% A traffic) —
recorded, not attempted. Size sweep vs cuBLAS over 12 shapes: headline
ties (1.00x), small/split-K shapes trail (0.27-0.58x); the two
synthetic-tolerance FAILs attributed to fp64 (cuBLAS fails the same bar).
bf16/tf32 mma probe: 2.00x — Ozaki 2-slice ceiling ~15.4 ms, implement.
Full suite after the campaign: 147/147 exercises, 4 languages, 0 failed.
- matrix-multiplication solution_sm121.mojo (b9ce7f9): CUDA FFMA kernel
rewritten in Mojo per steer (arch suffix in name). 8x8 SIMD register tile,
32B B vector loads, whole-K; smem/atomics/barriers not expressible in the
Mojo 1.2 driver path (documented in file). Measured 74.62 ms / 5.53 TFLOPS
on the perf shape = 2.7x behind the CUDA kernel, 2.6x behind cuBLAS — the
no-smem plateau. CUDA file stays the solution of record.
- matrix-multiplication Mojo round 2 (9b028a2): record corrected per steer —
smem/barriers DO exist in Mojo 1.2 max.gpu (round-1 probes used stale import
spellings); built the staged kernel (correct, all cases + 512^3 green) at
0.18 TFLOPS = 31x behind no-smem, on a demonstrated Mojo/NVPTX codegen cliff
(a wrong-twin of the same structure runs 5.4 TF; every isolated piece fast;
no structural variant crosses the cliff). solution_sm121.mojo (no-smem,
74.6 ms / 5.5 TF) stays the solution of record; staged variant shipped as
solution_sm121_staged.mojo with the full bisect trail in transcript-mojo.md.
- Final wrap-up (2026-12-01 evening): full suite re-run 147/147 full-pass,
0 failed (includes all four languages). cuBLAS bench harness committed
(bench.cu: 20-run averaged side-by-side table, context-poisoning and
uninitialized-MS artifacts fixed); it caught a real odd-K cp.async
alignment fault in our kernel (511x509x513) — fixed in all three kernels
(N%4/K%4 guard), official spec passes, all 12 shapes now measure: cuBLAS
leads everywhere (headline 1.12x = 29.0 vs 26.0 ms), our kernel 13.7-14.5
TF large-shape. Mojo round 3: Atomic.fetch_add verified (correction to the
round-2 record); line-by-line FFMA translation hangs at first enqueue (9
bisects all green in isolation — codegen pathology, documented); async_copy
API exists but device call blocked by the GLOBAL-pointer encoding constraint
(exact error recorded). TECHNIQUE_COVERAGE regenerated at 147 x 83 (row-argmax
and scatter-add added to the curated map), zero gap cells.
- Post-fix full-suite validation (2026-12-01 late): after the odd-K cp.async
alignment fix (24ab26c), tests/run_all_exercises.sh re-run fresh:
147/147 exercises full-pass, 0 failed, 588/588 per-language checks green.
PROGRESS.md full-suite section updated (two green runs recorded); README
challenge count corrected 125 -> 147. Mojo staged/translation kernels stay
parked on the documented codegen cliff (transcript-mojo.md round 3).

- Full-list techniques coverage (2026-12-02): per steer, coverage sent back
through all 147 problems against the FULL technique list — G01–G84 + T01–T106
+ M01–M27 + W01–W12 = 229 techniques (33,663 cells). New generator
tools/gen_full_coverage.py (TECHNIQUE_COVERAGE_FULL.md): G-series from the
existing curated maps; T/M/W from family-applicability maps + per-solution
source detectors (regexes over include-followed sources) with an explicit GAP
verdict kept visible by design. First render exposed 489 gap cells; the pass
worked them down: 19 problems had NO recorded benchmark (M27) — bench.cu
built for each at the perf shape, run under the flock lock, numbers appended
to their transcripts; staging techniques implemented + measured on the
regblock family — sparse-matrix-dense-matmul 1.41x (0.959 vs 1.356 ms,
k-fast float4 A-staging), batched-mm / grouped-gemm / lora-linear /
gated-attention flat (kept, no regression), linear-attention +2% (reverted,
OPT), fp16-batched-matmul already ships a cp.async pipeline (2.70x,
2026-11-29); a 2-stage pipeline probe on sparse-mm measured +2.8% (reverted,
OPT). Over-claimed family rules corrected against sources+transcripts (M09
tensor-core evaluations, M20 no-softmax problems, W01/W02 decode-shaped
only, M19 single-design kernels). Round 2 (same day) closed more gap clusters with measured evidence:
moe-expert-weight-gradient 1.06x (4.001 ms / 8.59 TF), multi-lora-batched-
linear 1.4x (k-fast coalescing fix — the old index order read at stride
K/N), softmax-attention-backward 1.04x; causal-attention's running-suite
failure (M=3 d=16) traced to an unclamped chunk f4-count and fixed (perf
shape unchanged); OPT verdicts recorded for the sparse-mm pipeline probe
(+2.8%), multi-lora (compute-limited), sliding-window (traffic-bound;
8x win is the documented multi-row redesign). Final counts after all rounds: Y 3018 / OPT 2591 / NA 12744 / GAP 9
(M02 x4, M13 x5 — left honestly visible). Suite re-run completed:
146/147 full-pass + causal-attention PASS standalone post-fix (its FAIL
row predated the mid-run fix) = 147/147 with one re-run.

- Per-arch specialization audit (2026-12-02 evening, steer): every
solution_common.cuh across all 147 problems audited for arch-class
techniques (wgmma, tcgen05/TMEM, TMA/cp.async.bulk, clusters/DSMEM, DPX,
setmaxnreg, mma.sync/wmma, cp.async pipelines, inline PTX). Exactly two
problems held tensor-core/async implementations in common — causal-attention
(tf32 WMMA QK) and fp16-batched-matmul (WMMA fast path + cp.async pipeline);
both split out into the three per-arch files, each with its own arch-carrier
notes, common keeping only arch-neutral kernels + dispatch via per-arch
launcher functions (ca_qk_launch / bmm_arch_launch). matrix-multiplication
and gemm were already fully specialized. Verification: both problems green
(all four languages), multiarch.sh 441/441 compile checks OK, full suite
re-run complete: 147/147 exercises full-pass, 0 failed — single clean run
after the split.
