# Transcript — multi-head-cross-attention (Triton, GB10 / sm_121)

**Problem (#26, hard):** non-causal SDPA — decoder queries Q (M,H,D)
attend to ALL encoder keys/values K/V (N,H,D); layout (position,
head, dim), element [p,h,d] at ((p*H+h)*D + d). Softmax over the key
dim with scale 1/sqrt(D); no causal mask; M ≠ N. Tolerance
2e-3 + 2e-3 rel.

## Design

Flash online softmax, one program per (head, query row-block) — the
#12 MHA prefill pattern generalized to cross-attention:

- Per-head views come free from the layout: Q rows and K/V rows both
  stride `H*D` with column offset `h*D` (passed as a scalar `off`).
  M and N are independent — the K/V streaming loop runs to N while
  the query block masks on M.
- BD = next_pow2(D) with zero-masked loads handles odd D (the spec's
  D=7 case) without a separate scalar path.
- fp32 `input_precision="ieee"` dots for QK^T and PV; standard
  (m_i, l_i, acc, alpha-rescale) online softmax over full N.

## Bugs hit

1. **Shared-memory overflow at large D** — BD=256 tiles with the
   default pipelining request 140-150 KB vs the 101 KB limit.
   Tuned per-BD: (BM,BN) = (32,64)/(32,32)/(8,32) for BD ≤ 64 /
   ≤ 128 / larger, with `num_stages=1` for BD > 128 (pipelining
   doubles the staged KV tile footprint).

## Spec harness (`harness/specs2/multi-head-cross-attention.py`)

fp64 reference (per-head `softmax(Qh @ Kh.T * scale) @ Vh`), 777-
prefilled outputs, 7 cases mirroring the CUDA spec: statement
example (hand-checked 3.0000/3.4067 values verified), M=1 N=1
(output = V), one-query N=2048, odd D=7, max H=64 D=256, moderate,
reduced perf shape. First-try logic otherwise.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-head-cross-attention --skip-cuda
PASS multi-head-cross-attention (triton:PASS pytorch:PASS mojo:PASS )
```
