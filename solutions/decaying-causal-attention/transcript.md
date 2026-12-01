# Transcript — Decaying Causal Attention (LeetGPU #92, medium)

## Goal

`output = (Q·K^T/sqrt(D) ⊙ mask)·V` where `mask[n,m] = gamma^(n−m)` for
m ≤ n else 0 — decaying causal attention **without softmax** (a linear-
attention variant). Q, K, V (N, D) fp32, tol 1e-3. Perf shape: N=4096,
D=64, gamma=0.9 (~4.3 GFLOP, 67MB score matrix if materialized).

## Design

Because there is no softmax, the whole thing is two GEMMs with an
elementwise mask in between — no online-softmax machinery needed. Final
design: a fully fused register-blocked double GEMM.

- Block tile 64 rows × 64 keys; K streams in 16-float smem chunks (gemm-v4
  style: 8 register loads → 16 FMAs per k).
- Score tile lives in registers (4×4 per thread, 16 accumulators); the
  causal decay mask (`m <= n`, `powf(gamma, n−m)`) is applied in-register
  and the tile is staged once to smem for the PV phase.
- O accumulators in registers: thread owns one row × 4 D-slices (16
  floats), consuming the S tile from smem against the staged V tile.
- **No score buffer in global memory at all** — the naive version's 67MB
  round trip disappears.
- Fallback (D > 64, D % 4 != 0, or N % 64 != 0): two-kernel path
  (scores-to-global with grid-stride, then PV), correct for any shape.

## Development

1. **v1 two-kernel** (thread per (n,m) score + thread per (n,d) PV):
   first version launched 65535 blocks without a grid-stride loop — for
   N=4096 the last 516 (n,m) pairs would be silently skipped. Caught in
   self-review before testing; added the grid-stride loop. PASS harness.

2. **v3 (float4 PV)**: 10.30 ms — no gain over v1's 10.25 ms (PV was not
   the bottleneck; the score kernel's 16.7M one-thread dots are).

3. **v2 fused per-row-block** (32-row tiles, smem key chunks, register PV
   accs, but still one-dot-per-thread scores): 7.79 ms — 24% better, exact
   match vs v1 (max diff 0).

4. **v4 fused register-blocked double GEMM**: **1.70 ms** — 6× over v1,
   4.6× over v2. CPU-verified on rows 0..63 during development (max diff
   2.5e-06, tol 1e-3) before porting. 40KB smem → 3 blocks/SM.

5. Port to solution.cu: kept the two-kernel path as fallback for shapes
   the fused kernel can't take; PASS all 11 harness cases; multi-arch OK.

## Verification

```
$ ./harness/test.sh decaying-causal-attention
== decaying-causal-attention
PASS
$ ./harness/multiarch.sh decaying-causal-attention
== decaying-causal-attention: sm_90 OK
== decaying-causal-attention: sm_100 OK
```

Harness cases (upstream functional list): single token, two tokens,
gamma=1.0 (no decay), gamma=0.1 (sharp recency), zero Q/K, all-negative,
pow2 (32, 64), non-pow2 (30, 100) — CPU reference computed row-by-row to
keep host memory small.

## Benchmark (GB10, sm_121, N=4096 D=64 gamma=0.9)

```
$ ./harness/perf.sh decaying-causal-attention
v1 two-kernel                                  10.2463 ms
v3 two-kernel + float4 PV                      10.2956 ms
v2 fused per-row-block                          7.7881 ms
v4 fused regblock 64x64 (shipped)               1.7007 ms   <- winner
v1 vs v2 max diff: 0
```

- v4 = **6× faster than the naive two-kernel** and reaches ~2.5 TFLOPS
  effective on 4.3 GFLOP (vs 0.42 for v1) — the register-blocked pattern
  from the shared-prefix attention work transfers directly once the
  problem is recognized as GEMM-shaped.
- float4 in PV: no effect (PV was never the bottleneck).
- The 67MB score-buffer round trip (write + read = 134MB ≈ 0.5 ms of pure
  bandwidth) is eliminated by fusion.

## Teaching pass

- **No-softmax attention is just a masked GEMM pair**: the moment the
  softmax disappears, all the online-softmax machinery (running max,
  rescale, exp) vanishes and the problem decomposes into two matmuls with
  an elementwise mask — which means the register-blocked GEMM pattern
  applies end to end, including fusing the mask into the epilogue.
- **Grid-stride or nothing**: capping `blocks` at 65535 without a
  grid-stride loop silently drops work when N·N > 65535·256 — 516 missing
  scores here, invisible in a smoke test and caught only by reading the
  launch arithmetic.
- **Fusing the epilogue GEMM**: the second GEMM (S·V) consumes the score
  tile straight from smem with register accumulators, so the intermediate
  never touches DRAM. This is the same "keep the intermediate in
  on-chip memory" idea as FlashAttention, minus the softmax.
- Register budget discipline: 16 score accs + 16 O accs + 8 staging regs
  ≈ 40 registers/thread — still enough occupancy at 256 threads/block
  with 40KB smem (3 blocks/SM).

## Vectorization round (audit 2026-11-29)

- Already vectorized in the fused row-block kernel: float4 V-tile staging into smem
  (`*((float4*)(V + m*D) + d4)` — gated on the head-dim alignment), plus the smem-tiled
  fused reduce-bleed structure. The score path reads K row-strided (lane-splits-d) —
  scalar by design (see attn-w-linear-bias for the register-pressure rationale).
- **Checklist**: vectorized I/O ✓ (float4 V staging, alignment-gated); smem tiling ✓;
  online-structure ✓ (decay recursion, no softmax by spec).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `seq_len % 64 == 0` all-or-nothing gate is removed: the fused
register-blocked kernel now launches with ceil-div blocks, so a ragged
seq_len keeps the vectorized bulk — the last (partial) 64-row block tile
is an edge tile whose threads were ALREADY guarded in-kernel (staging
fills 0 past N; O stores masked on my_n < N). The spec's ragged shapes
(N=30, N=100) now run the fused path instead of the two-kernel
whole-problem-scalar fallback. d_model % 4 != 0 stays on the fallback:
the fused kernel's float4 O stores at row bases my_n*D would fault —
alignment, not laziness.

Bench (perf shape seq_len=4096, d_model=64 — unchanged path): v4 fused
regblock 1.702 ms (shipped), vs two-kernel 10.29 ms. bench-local kernel
duplicates renamed (bench_pv_kernel / bench_fused_rb_kernel) to fix a
latent link clash with the solution TU. Harness PASS (incl. ragged N=30,
N=100 now on the fused path).
