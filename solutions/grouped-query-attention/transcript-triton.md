# Triton Transcript — Grouped Query Attention (LeetGPU #80, medium)

## Goal

Phase-2 Triton port of GQA: Q (qh,S,D), K/V (kvh,S,D), query head h
attends to kv head `h // groups` over ALL S keys (no causal mask),
`softmax(Q·Kᵀ/√D)·V`. fp64-verified spec (harness/specs2), atol=rtol
1e-4, 10 shapes from (4,1,1,8) MQA single-token to (32,8,512,128).

## Design

FlashAttention-style online softmax (same structure as the CUDA solve,
T36): grid (qh, ceil(S/BM), ceil(D/BD)); each program streams the kv
head's keys in BN-chunks, maintaining running row-max `m_i`, row-sum
`l_i`, and accumulator `acc (BM,BD)`. Scores computed with an inner
BK-loop over head_dim via `tl.dot(qv, tl.trans(kt), input_precision="ieee")`
— the tf32 default fails the 1e-4 fp32 attention bar (matrix-multiplication
lesson). Key masking: `tl.where(nmask, sc, -inf)` so padded keys
contribute exp(-inf)=0. KV head mapping: `kv = ph // groups`, one line.

## Development

### Attempt 1: direct port — passed first try

The kernel compiled and passed all 10 shapes on the first run. The
online-softmax pattern was already debugged in attn-w-linear-bias (#55):
running max update `m_new = max(m_i, max(sc, axis=1))`, rescale
`alpha = exp(m_i - m_new)`, `l_i = l_i·alpha + sum(p)`,
`acc = acc·alpha[:,None] + tl.dot(p, vv, "ieee")`.

## Result

PASS all 10 shapes. Files: solutions/grouped-query-attention/triton.py.
Verified with harness/test_phase2.py triton grouped-query-attention and
tests/run_exercise.sh grouped-query-attention.
