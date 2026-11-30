# Triton Transcript — Paged KV-Cache Attention (LeetGPU #86, medium)

## Goal

Phase-2 Triton port of vLLM-style decode attention over a paged KV
cache: K/V (num_blocks, B, H, D), block_table (batch, max_blocks)
int32 maps logical→physical blocks, one query per sequence. Full
(non-causal) softmax over ALL context_lens[s] positions, fp32, tol
atol=rtol=1e-3 (fp64 reference). Perf b=8 h=32 D=128 B=16 ctx=2048.

## Design

One program per (seq, head) producing ONE output row — the decode-shape
insight: tokens are the REDUCTION axis, not a tile axis (unlike prefill
flash attention where q-tiles × k-tiles form 2-D accumulators). So the
online softmax keeps a SCALAR running max/sum and a 1-D (BK,) D-vector
accumulator; per BT-token chunk the weights fold in with
tl.sum(p[:, None] * vv, axis=0). Physical block per token gathered
from the table row (tl.load(bt_ptr + s*MB + t//B)), K/V base
((phys*B + t%B) * H + h) * D cast to int64 (pool × B × H × D can
exceed 2³¹ at perf size: 130 blocks × 16 × 32 × 128 = 8.5M — fine,
but int64 keeps the 65k-context constraint safe).

## Development

### Attempt 1: 2-D accumulator + running store through output — shape error

First draft copied the prefill flash pattern: (BT, BK) accumulator with
a "store partial, reload, rescale" trick through the output buffer.
Triton rejected it: the store pointer is 1-D (one output row) but
acc_new was 2-D. The rescale-through-global-memory pattern doesn't
type-check when the tile's first axis is the reduction axis.

### Attempt 2: scalar m/l + 1-D acc — PASS

Restructured to scalar m_i/l_i and a 1-D acc: per chunk,
`acc = acc*alpha + tl.sum(p[:, None]*vv, axis=0)`; final
`store(acc / l_i)`. All 7 spec cases pass, including ragged ctx=6 with
B=4 (partial last block) and ctx=30 with B=16.

### Spec-side fix: block_table on CPU

torch.randperm with a CPU generator returns a CPU tensor; .int() kept
it there and Triton refused the pointer ("cpu tensor?"). Fixed in the
spec (perm.cuda()) — a harness-data issue, not a kernel issue.

## Result

PASS all 7 shapes. Files: solutions/paged-attention/triton.py. Verified
with harness/test_phase2.py triton paged-attention and
tests/run_exercise.sh paged-attention.
