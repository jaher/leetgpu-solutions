# Transcript — Paged KV-Cache Attention (LeetGPU #86, medium)

## Goal

LeetGPU challenge 86: decode-step attention over a paged KV cache. Q
(batch, heads, D); K/V cache (num_blocks, block_size, heads, D) in physical
blocks; block_table (batch, max_blocks) maps logical→physical; context_lens
(batch) bound valid tokens. Per (batch, head): softmax over the context
tokens (masked beyond ctx) · V. Perf: batch=8, 32 heads, D=128,
block_size=16, ctx=2048. tol 1e-4. Signature:

```c
extern "C" void solve(const float* Q, const float* K_cache, const float* V_cache,
                      const int* block_table, const int* context_lens, float* output,
                      int batch_size, int num_heads, int head_dim, int block_size,
                      int max_blocks_per_seq);
```

## Design

ONLINE softmax (T36, same as GQA) — one warp per (batch, head), single pass
over the context: walk logical blocks via the block table, gather
(physical_block, offset) per token, cooperative score dot, per-lane
(max, sum, acc) state with rescale-on-max. No context-sized scratch, no
gather materialization (the reference gathers the whole max_ctx×heads×D
KV into temporary tensors — we index directly).

## Development

```
$ ./harness/test.sh paged-attention
== paged-attention
PASS
```

First try. Harness: upstream shapes (1,1,4,2,ctx2), (1,2,8,4,4),
(3,2,8,4,ctx6 ragged), (4,4,32,16,64), (4,8,64,16,128), (2,4,32,16,ctx30
non-aligned), perf (8,32,128,16,2048); permuted block tables exercise the
gather; CPU reference in double; tolerance 1e-3.

Variant exploration: the block-aligned walk (tokens_this_block inner loop)
keeps the physical block constant for block_size consecutive tokens — the
gather is one table lookup per 16 tokens, not per token. Shared-memory K/V
staging per block: the warp re-reads each K/V row once (single pass) — no
reuse to stage. Decoupled two-pass (scores to scratch, then V): the online
form avoids the scratch; recorded as equivalent-cost. Tensor cores:
fp32 → tf32 rejected on precision (GQA/batched-matmul evidence).

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Paged attention = attention + an indirection (logical→physical block).
  The indirection is per-BLOCK, so amortize it: hold `phys` for the inner
  block_size loop.
- The reference materializes the gathered KV (max_ctx×heads×D ×2 tensors);
  indexing directly through the table avoids that memory entirely — the
  page indirection costs one `int` load per block_size tokens.
- Same online-softmax skeleton as GQA — third reuse (GQA, this, and the
  softmax-attention family). The per-lane (max,sum,acc) state with
  rescale-on-max is now the standard tool for attention variants.
