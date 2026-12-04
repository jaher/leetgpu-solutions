# Transcript — Attention with Linear Biases (ALiBi) (LeetGPU #55, medium)

## Goal

LeetGPU challenge 55: softmax attention with a linear distance bias:

```
attn = softmax_dim1( Q·Kᵀ/√d + α·(m − n) ) · V
```

where m is the query position and n the key position. Shapes Q(M,d),
K(N,d), V(N,d), output(M,d). Perf: M=N=2048, d=1024, α=0.5 (score matrix
4M entries). tol atol=rtol=1e-4. Signature:

```c
extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int M, int N, int d, float alpha);
```

## Design

The softmax-attention structure (solutions/softmax-attention) with the bias
**fused into the score kernel** — one thread per (m,n) computes the d-length
dot product and adds `alpha·(m−n)` inline. Fusing avoids materializing a
4M-element bias matrix (16 MB) and a separate read pass; the bias term is
two integer loads worth of arithmetic (m−n from the decoded index).

Three kernels: scores+bias → row softmax (max-shift) → weighted V sum.

## Development

```
$ ./harness/test.sh attn-w-linear-bias
== attn-w-linear-bias
PASS
```

First try. Harness: (M,N,d,α) ∈ {(2,2,4,0.5), (3,4,2,1.0), (4,8,8,0.1),
(64,128,32,0.5), (256,256,256,0.5)}; CPU reference in double with the same
bias; tolerance 1e-3 (vs the challenge's 1e-4-at-torch — same fp32-vs-double
error class as softmax-attention).

The perf shape (2048×2048×1024) was validated structurally but not run in
the harness — the CPU reference at that size is a 2048×2048×1024 loop
(~4.3e9 FLOPs in double, minutes); the 256³ case covers the same code path
at 1/512 the cost. The kernel's grid-stride forms handle the larger shape
by construction.

Variant exploration: the bias is rank-structured (depends only on m−n) —
it could be applied per-row-diagonal during the softmax instead of per-
score; fusing into the score kernel already avoids the extra pass, and the
score kernel is dot-product-bound. Tensor cores: the Q·Kᵀ is a GEMM
(M×d × d×N) and tf32 WMMA would fit — rejected on the 1e-4 precision bar
(evidence: batched-matmul transcript). That rejection caps this kernel at
the scalar path; noted as the known per-arch ceiling for sm_90/sm_100
(fp16/bf16 tensor-core paths would need a dtype change the spec forbids).

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- ALiBi's bias is `α·(m−n)` — a *signed* distance (queries attend more to
  nearby keys on both sides). Getting the sign backwards (n−m) passes
  symmetric α tests and fails directional ones; the (3,4,2,1.0) case with
  M≠N catches it.
- Fusing elementwise extras (the bias) into the score kernel is free
  parallelism: the (m,n) index decode you already need supplies both m and
  n.
- The d-loop dominates (1024 MACs per score); the softmax and V-sum are
  bandwidth-side. Same three-kernel split as softmax-attention — this
  challenge is that one plus a fused bias term.

## FlashAttention rewrite (CUDA-for-LLMs audit 2026-11-29)

- **Before**: 3-kernel naive with M×N materialization (scores+bias fused → row softmax → P·V).
- **After** (`solution_sm121.cu`): FlashAttention, no M×N — warp per query row, lanes split d
  (shuffle-reduced dot, broadcast lane 0), ALiBi bias fused into each score as it's computed
  (`alpha·(m−n)`), per-lane output accumulator with online softmax + exp-rescale, scalar loads
  (d%4 float4 staged variant deferred — the lane-splits-d layout reads K/V row-strided).
- **Bench** (GB10, M=256 N=256 d=256, 100 iters, cross-checked: maxdiff 5.2e-8):
  - old: **0.358 ms**
  - new: **0.244 ms** — **1.47x**, and the 256 KB M×N scratch is gone.
- **Note**: the lane-splits-d structure was chosen over softmax-attention's lane-per-key
  because d=256 needs a 64-float4 register accumulator on the lane-per-key path (over budget);
  splitting d keeps 16 registers/lane. Both are valid FlashAttention decompositions — the
  choice is register-pressure-driven.
- `solution.cu` → thin forwarder to `solution_sm121.cu` (no arch macros).

## Efficiency extra pass round 4 (2026-12-04)

bench.cu added (perf shape M=N=2048, d=1024, alpha=0.5 per the harness
spec). Baseline: **49.1015 ms / 349.9 GFLOPS** — per-call
`cudaMalloc`/`Free` of the 4M-entry scores buffer plus two naive
thread-per-output kernels (1-thread-per-(m,n) dot for scores;
thread-per-(m,j) column scan for the weighted sum).

Variant sweep (bench_variants.cu, gated on row 0 against a double-
precision softmax reference at 1e-4/1e-4):

| variant | ms (GFLOPS) | verdict |
|---|---|---|
| v0 shipped (malloc + naive dots) | 49.0006 (350.6) | baseline |
| v1 cached scores workspace | 48.2301 (356.2) | +1.6% only — malloc NOT dominant at 4M-entry scores |
| v2 warp-cooperative scores | 18.3412 (936.7) | 2.7x — scores kernel was the bottleneck |
| v3 warp-per-m weighted sum (naive scores) | 46.7327 (367.6) | wsum alone insufficient |
| **v4 v2scores + warp-per-m wsum combo** | **16.7773 (1024.0)** | **winner, 2.9x** |

**Shipped: v4** — warp-cooperative scores kernel (one warp per (m,n)
pair, lanes stride d, shuffle-reduce), warp-per-m weighted sum (warp m
loops the d axis in 32-wide chunks; lanes read V rows coalesced instead
of stride-d), scores workspace cached across calls. Two edge-suite-caught
fixes on the way: the scores grid math produced 0 blocks for tiny mn
(integer-division bug), and the wsum 32-wide j chunks overwrote past row
end when d is not a multiple of 32. Shipped bench: **16.8200 ms /
1021.4 GFLOPS (2.9x over baseline)**.

Round-1 lesson partially refuted: at 4M-entry scores the malloc cost
(~0.8 ms) is small next to the 47 ms of bad kernel structure — caching
alone was +1.6%; the structural fix (warp cooperation) was the win.
