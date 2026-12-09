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

## Deep optimization round (audit 2026-11-30)

Perf shape batch=8, heads=32, D=128, block_size=16, ctx=2048 (0.5 GFLOP).
Baseline (warp-per-(b,h), serial per-token online softmax): **48.19 ms** —
5 shuffles + 2 exps per token serialized.

Shipped replacement: two kernels — (1) warp-per-(b,h) with lane-per-token
inside 32-token chunks (warp-reduce max per chunk, write weights
w[n] = exp(s − mx) to a padded global scratch, warp-summed z), (2)
thread-per-(b,h,d) reading the cached weights and accumulating its V
feature. **48.2 → 5.60 ms (8.6x)**. Debug notes: the last solve() argument
is max_blocks_PER_SEQ (blocks, not tokens — the first install computed a
32x-oversized scratch and still passed, masking the bug until the bench
used the right value); z must be warp-SUMMED (each lane holds only its own
tokens' partial).

Measured rejections: thread-per-(b,h,d) full-redundancy single kernel
34.4 ms (34x score redundancy overflows L2); lane-split-dot 52.5 ms
(work starvation); block-per-(b,h) score kernel 5.62 ms (extra syncs).
PyTorch batched-gather einsum 13.5 ms vs shipped per-seq loop 7.34 ms
(the (B, maxL, H, D) gather materializes 268 MB×2 — rejected); Triton
stands at 2.28 ms.

## Round 18 — tensorization adjudication + coop-8 score kernel (2026-12-09)

Queue item 09. The round's premise (tensorize) was adjudicated first:

**Tensor cores: NO-GO by arithmetic-intensity math.** At the perf shape
(batch=8, heads=32, D=128, bs=16, ctx=2048) the total work is 0.268
GFLOP against 537 MB of K+V traffic — 0.5 flop/byte. The whole problem
is a 268 MB KV read at ~230 GB/s; mma.sync cannot make DRAM faster.
A fused flash tensor kernel would also have only 16 CTAs of parallelism
(256 (b,h) rows / 16-row tiles — vs the GQA win's 512), starved at
~1/32 of the tensor rate. Nothing to measure; the design cannot beat
the memory floor.

**What WAS shippable: the remaining serial score dot.** The shipped
kernel-1 re-read ALL of K in its exp pass (lane-per-token computes each
score twice: once for the max pass, once for exp). Two changes:

1. **Coop-8 dot**: 4 subgroups of 8 lanes per warp; each subgroup
   cooperates on ONE token with D split 8 ways (16 dims serial per
   lane, float4 loads), 3-round subgroup butterfly completes the dot,
   subgroup-role-0 lane stores the raw score, across-subgroup max
   shuffle updates the running max in the same pass. 4 tokens per
   warp-step instead of 32, but each lane does 16 serial FMAs per
   token instead of 128 — the same FMA count with 8x the load width.
2. **Raw-score staging**: pass 1 stores RAW scores to the scratch
   buffer; pass 2 (exp + z) reads the scratch — L2-hot, 8 KB per
   (b,h) — and never touches K. K is read exactly once.

**Measured** (perf shape, best of 5, under flock): kernel-1 alone
4.380 → 1.252 ms; solve() end-to-end **5.737 → 2.652 ms (2.16x,
−53.8%)**. Kernel-2 (V walk) is DRAM-saturated — 268 MB in 1.16 ms =
231 GB/s ≈ 85% of GB10 peak — and is unchanged; every alternative
layout measured (warp-gang full-D with block reduce 1.94 ms; per-dim
scalar 1.14–1.37 ms; lane-per-token micro 0.23 ms but 128x the
reduce cost) loses or ties.

**Correctness gate**: the 8-way pairwise summation measures 2.0e-9
against an fp64 weight reference — BETTER than the old serial order's
5.3e-9 (pairwise error growth) — and full solve() measures 0/384
sampled (b,h) cells outside the 1e-3 harness bar at ctx=2048/256/64.
Debug trail worth recording: the first "8-way split" implementation
measured 0.505 ms and 1.8e-2 error — it summed a DIAGONAL (token i ×
slice i), not a dot, because lane-per-token lanes hold different
tokens; a D-split requires the cooperating lanes to share ONE token,
which is exactly the subgroup structure above. The 0.26 ms pure-K-read
floor says kernel-1 still has ~5x headroom, but the residual is the
16-serial-FMA chain, and wider cooperation (coop-16) halves token
parallelism — the design point is a judgment call, measured at the
sweet spot.

Dispatch: D == 128 takes the coop-8 kernel; every other D (4..64,
non-multiple) keeps the shipped serial kernel verbatim — the coop-8
slice decomposition needs the exact 8x16 float4 layout. Harness: all 7
cases PASS (upstream example, ragged, non-aligned ctx, perf shape);
multiarch sm_90a/sm_100a/sm_121 compile OK; triton/pytorch legs PASS
(mojo leg: pre-existing platform gap, binary absent from /tmp/p2env).

**Verdict: WIN-SHIPPED** — decode-side honesty notwithstanding, this
problem still had a compute-side (not memory-side) 4.4 ms serial
chain; removing it halves the total. The tensor-core premise was
wrong, but the round's benchmark discipline found the real win.
