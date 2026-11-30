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

Pending per-problem hand-work: 17 Mojo conversions where the auto-converter
hits typed-param contracts (Float64 kernel params need Float32 at the enqueue
site) — differential-attention, distillation-kl-divergence, mha-latent,
split-kv, rms-norm-backward, multi-lora, muon, kimi-delta, segmented-prefix-
sum, ssm-selective-scan, fused-mamba2-ssd-scan, fused-residual-add-layernorm,
fused-linear-cross-entropy, adder-transformer, llama-block (done), fp8-gemm,
fp4-matmul.
