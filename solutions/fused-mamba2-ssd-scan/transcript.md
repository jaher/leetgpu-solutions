# Fused Mamba-2 SSD scan — transcript

## Goal
Per (batch, head) selective SSM: state S (head_dim × state_dim) decays by
`exp(A_h·Δt)` per token (Δt = softplus(dt + bias)), takes the rank-1 update
`Δt·x_t ⊗ B_t`, reads out `y = (S·C + D·x) ⊙ silu(z)`. Perf shape batch=2,
seq=4096, heads=32, hd=64, groups=4, sdim=128 — 64 independent (b,h) chains of 4096
dependent steps.

## Design (shipped)
One BLOCK per (b, h) sequence: 64 blocks run concurrently, each streaming its 4096-step
recurrence with the state S (64×128 = 32 KB) in dynamic shared memory:

- per step: **decay + rank-1 fused into one pass** (`S = S·decay + Δ·x⊗B` — one
  barrier instead of two), then the readout (S·C + D·x) ⊙ silu(z) with
  **4-lane subwarp cooperation** per state row (each lane sums 32 of 128 elements, a
  2-step shuffle reduce) — 256 threads all busy instead of 192 idle.
- Softplus, D-skip and silu gate fully fused; B/C read the head's group slice.

## Development (failures and fixes)
- **Grid-coordinate abuse.** The first draft smuggled num_heads/num_groups through
  gridDim.y/z to avoid extra kernel params — unreadable and wrong-prone; rewritten
  with explicit parameters.
- **Divergent full-mask shuffle hang.** The subwarp readout guarded the shuffle with
  `if (p < head_dim)` — for head_dim < 64 (the tiny spec cases) lanes diverged at a
  full-mask `__shfl_down_sync`, hanging the GPU at 96% until killed. Fix: compute the
  shuffle unconditionally (dead lanes contribute 0). The same class as the
  softmax-attention lesson — recorded again because it fired.
- Spec compile fix (std::vector brace-init ambiguity) — mechanical.

## Verification
- `./harness/test.sh fused-mamba2-ssd-scan` → **PASS**: statement example (hand-checked
  Sₜ and y values), tiny multi-head/multi-group, dt = +30 (softplus/decay extremes:
  A·Δ as low as −480 → decay underflows to 0 cleanly since A < 0), seq=256, perf
  shape — double-precision reference, tolerance 2e-3. Decay never overflows: A < 0
  forces decay ≤ 1.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral sequential scan).

## Benchmarks (GB10, 2026-11-29, batch=2 seq=4096 H=32 P=64 G=4 N=128, best of 5)
- 3-pass per step (separate decay barrier): 51.1 ms
- fused decay+rank-1 (2 barriers/step): 47.9 ms
- + subwarp-cooperative readout (shipped): **29.2 ms** — 1.75× cumulative. The
  remainder is the dependent-chain floor: 4096 steps × 2 barriers ≈ 8192 block syncs
  (~1 µs each) ≈ 8 ms, plus ~96 element-ops/thread/step.
- **Checklist**: smem-resident state ✓; fused softplus/gate/skip ✓; subwarp
  readout ✓; the chunked-SSD quadratic form (the statement's suggested GEMM-mappable
  restructuring) — evaluated: it converts the 4096-step chain into intra-chunk
  (L×L) quadratic forms + inter-chunk state GEMMs, but at 64-way (b,h) parallelism
  the sequential scan already saturates the memory system and the chunked form's
  extra FLOPs (L² dots per chunk) would add ~2× the arithmetic; deferred with
  reasoning.

## Teaching pass
- Latency-bound recurrences parallelize across the BATCH dimension, not the chain:
  64 blocks each running a serial scan beat any within-chain restructuring that adds
  FLOPs, until the block count stops covering the SMs (64 < 148 SMs here — the
  chunked form's extra parallelism would pay only for longer batches).
- Barrier count is the scan's currency: fusing decay into the rank-1 update removed
  a third of them; the readout's idle-thread fix removed most of the remaining
  per-step latency.
- The divergent-shuffle hang fired AGAIN (third time this project: softmax-attention,
  hamming... no — softmax and now this). Standing rule, now in memory: a full-mask
  shuffle must be reachable by every lane of the warp, period.

## Round-22 p05 chunked-SSD adjudication (2026-12-12, NO-GO with numbers)

Round 22 family B targeted this problem ("64 dependent (b,h) chains: deepen
chunking, tensorize intra-chunk"). The problem statement itself invites the
chunked form, so both a scalar and a tensor-core version were built, verified,
and measured. The shipped serial scan stands.

| variant | ms/call | vs shipped |
|---|---|---|
| **shipped serial scan (kept)** | **28.89** | — |
| scalar chunked SSD (exact, worst=0) | 51.73 | −79% (slower) |
| mma-carry chunked (fp16x2 Ozaki-2) | 44.83 | −55% (slower) |

### The algebra is sound — and was verified

```
loga_t = A_h * Delta_t          (<= 0, since A_h < 0)
cum_t  = sum_{u<=t} loga_u      (monotone decreasing)
y_t = exp(cum_t)(S_0 . C_t) + sum_{s<=t} exp(cum_t-cum_s) Delta_s (C_t . B_s) x_s
```

so the intra-chunk term is a masked quadratic form `(L o (C @ B^T)) @ X` with
`L[t,s] = exp(cum_t-cum_s) Delta_s`. Verified against the serial recurrence to
**1.8e-15** in numpy, and the CUDA implementation reproduced the shipped kernel
**exactly (worst = 0)** on all 6 correctness shapes including multi-chunk
(seq=256 -> 8 chunks).

Two properties make this safe here where kimi-delta-attention's chunked form
was not (round-22 p04): the decay is a **scalar** per step rather than a d×d
matrix product, so there is no association whose fp32 rounding could drift
chaotically; and `exp(cum_t - cum_s) <= 1` for `t >= s`, so the mask cannot
amplify. Computing it as an exp of a **difference** (never a division by a tiny
`cum_s`, which reaches ~1e-61 over 128 steps) is what keeps it finite.

### Why it is still slower

1. **The dependent chain was never the wall-clock bottleneck.** The shipped
   kernel already runs 64 independent (b,h) chains on a 48-SM part (1.3 waves),
   so chain latency is hidden by chain parallelism. Shortening the chain buys
   less than the paper arithmetic suggests.
2. **Chunking adds work the shipped kernel never pays.** Per chunk the scalar
   version spends 29% on the `BC` matrix (`C*C*state_dim` = 131072 ops) and 57%
   on the chunk-carry contraction — 86% combined, neither of which exists in
   the serial form.
3. **The carry matmul does not amortize.** `X^T @ diag(w) @ B` has K = cn = 32,
   so an m16n8k16 mma runs only 2 k-steps while the fp16x2 Ozaki-2 split costs
   3x the mma issue rate. Measured: the mma carry is *slower* than the scalar
   loop it replaced.
4. **There is no staging traffic to cut.** Unlike shared-prefix-attention
   (round-22 p03, −49.8%), where a 1.17:1 load:FMA ratio and 38.7 GB of prefix
   re-reads were the real limiter, this kernel reads each token once and keeps
   S in shared memory. The pathology that made p03 win is simply absent.

### Probe-caught issues (recorded so they are not repeated)

- **smem over-request is silent.** The first chunk size (C=64) needed 144.5 KB;
  `cudaFuncSetAttribute` was silently refused above the 99 KB cap and the kernel
  ran on default smem reading garbage — every shape "failed" with worst ≈ 995.
  C=32 (80.2 KB) fits and is exact. This is the same trap recorded for
  shared-prefix and the GB10 smem facts.
- **Misaligned `float2` shared reads.** The carry's A operand is read
  *transposed* (`A[p,k] = x[k,p]`), so consecutive k are `head_dim` apart and a
  float2 load faults for odd p (`compute-sanitizer`: "Invalid __shared__ read
  ... misaligned"). Scalar loads fix it.
- **Fragment packing.** Duplicating a float2 pair across `a[0]`/`a[1]` instead
  of loading the four distinct (row, k-half) combinations silently multiplies
  the wrong terms; the m16n8k16 layout needs `a[0..1]=A[g][2t,2t+1]`,
  `a[2..3]=A[g+8][2t,2t+1]`, `a[4..5]=A[g][2t+8,..]`, `a[6..7]=A[g+8][2t+8,..]`.
- The mma-carry variant additionally has an unresolved correctness gap at
  `head_dim=64` (exact at hd=16/32, wrong at hd=64 — the M-tile loop). It was
  not pursued further because it was already 55% *slower* than the shipped
  kernel, so fixing it could not produce a shippable win.

Verdict: **NO-GO** — the shipped serial scan stands as the measured winner.
