# Adder Transformer — transcript

## Goal
Batched autoregressive inference of the AdderBoard 10-parameter transformer (hidden
dim 2, 1 head, vocab 10): prompts [batch, 31] int32 → 11 decode steps of logits
[batch, 11, 10]. Perf shape batch=100,000. The architecture is fully specified down
to constants (ε=1e-6, ω=2π/19, S²=ln10/(√2(cos 0.3ω − cos 0.7ω))).

## Design (shipped)
One thread per batch element — the model is ~2k flops per element over 42 positions,
so batch parallelism is the only axis that matters:

- Prompt processed once with a KV cache in registers (`Kc[42][2]`, `Vc[42][2]`,
  `h[42][2]` — hidden dim 2 makes the whole stream fit in registers).
- Each decode step computes only the NEW token's position (causality fixes all earlier
  positions' hidden states), appends its K/V, attends over the cache, and emits logits
  from the tied embedding.
- Exact equation order per the statement: raw-embedding residual (pre-norm), QK-norm
  before RoPE, output projection `[0, attn0]`, MLP on the unit-RMS of the
  post-attention hidden with `up = [base, base]`, `carry·(mix1 − mix0)`.

## Development (failures and fixes)
- First draft carried leftover scaffolding (a dead `r0`/`lg` from restructuring the
  decode loop) — cleaned before first compile.
- No math failures: the GPU matched a from-scratch double-precision CPU implementation
  of every equation on the first spec run, including the 100k perf case.
- Design note: the statement's step 2 norm feeds attention only — the residual adds the
  RAW embedding (pre-norm architecture). Reading "normed hidden" as the residual base
  would silently change every hidden state; the double reference kept this honest.

## Verification
- `./harness/test.sh adder-transformer` → **PASS**: statement example prompts ((3,5)
  and (99,1)), single batch, random 100-batch with sparse-digit prompts, perf shape
  100k — all against the independent double CPU decode, tolerance 2e-3.
  (The real trained weights aren't published with the challenge, so decoded-sum
  accuracy can't be asserted — only equation fidelity, which is what the spec checks.)
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral scalar math).

## Benchmarks (GB10, 2026-11-29, batch=100000, best of 5)
- **5.62 ms** end-to-end: 100k threads × 42 positions × O(42) attention ≈ 2k flops
  each, plus the 44 MB logits write. Launch-bound and register-resident; no further
  structure to exploit (batch is embarrassingly parallel, per-element work tiny).
- **Checklist**: register KV cache ✓ (hidden=2 → 3×42×2 floats/thread); vectorized
  I/O — the output write is contiguous 10-float rows, f4-able but the kernel is
  decode-latency-bound, not bandwidth-bound; smem/tensor cores — NA (hidden dim 2).

## Teaching pass
- Tiny-model transformers are latency problems, not matmul problems: one thread per
  sequence with register-resident KV beats any shared-memory tiling when the hidden
  state is two floats wide.
- Causal decoding means the prompt pass is the only O(L²) work; each decode step is
  O(L) against the cache. The cache lives in registers here because d_model=2 —
  the same structure scales to smem/L2 for real widths.
- When the spec pins every constant (norm ε, RoPE ω, QK-norm scale as a closed-form
  expression), implement it literally and verify against an independent double
  implementation of the same text — ambiguity in reading the spec (raw vs normed
  residual) is the real risk, and only a second reading catches it.
