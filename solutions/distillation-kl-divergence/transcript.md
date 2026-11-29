# Distillation KL divergence — transcript

## Goal
Per-row forward KL(teacher ‖ student) over (N, V) temperature-softened logits.
Perf shape N=2048, V=128256, T=2 (2.1 GB of logits read — the whole problem is one
streaming pass). Logits up to ±500; `kl` arrives un-initialized.

## Design (shipped)
One block per row, ONLINE softmax carried per element-strided scan — a single pass over
both tensors:

- per-thread running state (ma, La, S) for the teacher and (mb, Lb) for the student,
  where S accumulates `exp(a − ma)·(a − b)`; on each new max the state rescales by
  `exp(m_old − m_new)` (with the −∞ idle-lane guard from the softmax work).
- `kld_merge` butterfly: a 5-tuple (two maxima, three sums) folds across lanes then
  warps, rescaling on every merge.
- Closed form in the epilogue (no second pass, no log-of-each-element):
  `KL = S/La + (mb − ma) + log(Lb/La)` — derived from log p = a − ma − log La,
  log q = b − mb − log Lb.
- Every exponential's argument ≤ 0 by construction; logits/T can't overflow.

## Development (failures and fixes)
- No correctness failures: spec passed on the first run (both statement examples
  hand-checked, ±500 logits at T=0.5, non-multiple-of-block V, identical-distribution
  zero case).
- Design note: the naive two-pass structure (max pass, then sum pass) reads 4.2 GB and
  would land ~2x off the streaming peak. The online single pass reads 2.1 GB once.

## Verification
- `./harness/test.sh distillation-kl-divergence` → **PASS**: statement examples 1 and 2
  (1.1504 / 0.3202 hand-checked), identical distributions → 0, extreme ±500 logits,
  V=257 (non-multiple-of-block), perf shape — double-precision reference, tolerance
  1e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral online softmax).

## Benchmarks (GB10, 2026-11-29, N=2048 V=128256 T=2, best of 5)
- online single pass (shipped): **9.04 ms** — 2.1 GB read at **232 GB/s**, AT the
  measured GB10 DRAM streaming peak. Nothing left.
- two-pass structure (max then sums): estimated ~18 ms — not shipped.
- **Checklist**: coalescing ✓; online softmax ✓ (the "CUDA for LLMs" pattern applied
  to a divergence instead of an attention row); warp shuffles ✓ (5-tuple butterfly);
  vectorized I/O — evaluated: V=128256 % 4 = 0, float4 loads would shave instruction
  count but the kernel is at the DRAM peak — no headroom (same verdict class as
  reduction); tensor cores — NA.

## Teaching pass
- KL(teacher ‖ student) is a softmax pair plus a weighted mean of (a − b). The
  identity `KL = Σ p(a−b) + mb − ma + log(Lb/La)` collapses the whole thing into one
  streaming accumulation with two online-softmax states and no per-element log —
  the log only appears once, on the ratio of the two normalizers.
- The online-softmax rescale generalizes to any per-row statistic of the form
  `Σ exp(a − ma)·f(a, b)`: carry f's accumulation alongside (m, L) and rescale it with
  the same factor on every max update. That's the third field in the butterfly.
- A kernel at 232 GB/s on a 2.1 GB stream is done. The two-pass "obvious" structure
  doubles the traffic for nothing — measure the streaming peak first and design to
  one pass.
