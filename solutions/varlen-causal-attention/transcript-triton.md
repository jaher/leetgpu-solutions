# Triton Transcript — Variable-Length Causal Attention (LeetGPU #102)

## Goal

Phase-2 Triton port of packed varlen causal self-attention: Q/K/V (T, d),
cu_seqlens (S+1) marks sequence [cu[s], cu[s+1]); token at in-sequence
position p attends to positions 0..p of its own sequence. fp32, fp64
reference, tol atol=rtol=1e-4. Perf T=8192, S=32, d=64.

## Design

Flash-style online softmax, one program per (sequence, query-block) —
grid (S, ceil(max_len/BM)) with max_len read host-side from cu_seqlens
(one .item() sync, S ≤ 256). The program loads its sequence bounds
from cu_seqlens ON DEVICE (st, en); keys stream in BN chunks with the
causal mask rn <= rm plus in-range masks, scores via BK-chunked ieee
dots (q loaded per chunk, (BM, BK)), V update single-shot full-width
per n-chunk (BN, BD) — queries are a TILE axis here (prefill shape),
unlike paged decode #86 where tokens were the reduction axis. Ragged
tails handled by qmask/kmask; rows before any allowed key get -inf →
exp guard via the standard m_new -inf → p=0 path.

## Development

### Attempt 1: mixed tile/chunk d-axes — two dot shape errors

First draft hoisted the query tile to full width (BM, BD) outside the
n-loop but chunked K to (BN, BK) inside — tl.dot rejected the
mismatched reduction dims (64 vs 32); after moving q into the k0 loop,
the V update still mismatched (acc (BM, BD) vs dot output (BM, BK)).
Fixes: q per-d-chunk inside the score loop (matching GQA #80's
structure), V update single-shot full-width (no inner loop) — acc
(BM, BD) = dot(p (BM, BN), vt (BN, BD)).

### Attempt 2: PASS

All 10 spec cases pass, including the statement example (row 2 =
[3.4898, 4.4898, ...] with the two-token first sequence), len-1
sequences ×16, non-pow2 lengths, zeros, negatives, and many-short +
one-long ([2]*8 + [200]).

## Result

PASS all 10 shapes. Files:
solutions/varlen-causal-attention/triton.py. Verified with
harness/test_phase2.py triton varlen-causal-attention and
tests/run_exercise.sh varlen-causal-attention.
