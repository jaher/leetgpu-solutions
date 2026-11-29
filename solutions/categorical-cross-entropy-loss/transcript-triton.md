# categorical-cross-entropy-loss — Triton transcript

## Goal

LeetGPU #25 (medium), phase 2, Triton path: mean over N rows of
`log_sum_exp(row) − logit[row, true_label]` (stable via max
subtraction), logits (N, C) fp32 with C up to 1000, atol=rtol=1e-5.
Perf N=10000, C=1000.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Row-parallel: one program per row; two C-chunked passes (running max;
then exp(x−m) accumulation) produce a stable log-sum-exp, then the true
logit is gathered by label and `lse − true_logit` goes to a per-row
partial. A one-block kernel averages the N partials. C is runtime with
a masked tail (BLOCK_C=256).

## Development

First try passed. The two-pass-per-row structure (max then sum) avoids
a third full read of the row: the max pass is one read, the exp pass
re-reads — total 2 reads of the 40 KB row, L2-resident on the second.

## Verification

`python3 harness/test_phase2.py triton categorical-cross-entropy-loss`
→ PASS (6 cases: fixed rows incl. the [1000, 1] overflow case, 64×32,
1024×256, and the 10000×1000 perf shape, 1e-5 vs the torch reference
chain).

## Benchmarks (GB10, sm_121; N=10000, C=1000, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton row-parallel | 0.182 ms | 440 GB/s* |
| F.cross_entropy (torch native) | 0.404 ms | 198 GB/s |
| pytorch rowwise chain | 1.085 ms | 74 GB/s |

*Partially L2-resident (40 MB logits vs 24 MB L2).

## Teaching pass

- Row-parallel log-sum-exp with a 2-pass loop is 2.2× torch's native
  cross-entropy at this shape — the library fuses less aggressively
  across the (max, exp, sum, log, gather, mean) chain.
- `tl.load(lg_ptr + row*C + lab)` gathers the true logit in one
  instruction — no take_along_axis machinery.
- The per-row partial + one-block mean reuses the dot-product pattern;
  row count (10000) sizes the reduce block (16384 lanes).
