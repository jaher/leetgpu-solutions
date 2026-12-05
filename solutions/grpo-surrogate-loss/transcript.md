# grpo-surrogate-loss — transcript

## Goal

LeetGPU #109 (medium). GRPO loss, three fused ideas: (1) group-normalized
advantages `A[b,g] = (R−μ)/(σ+1e-8)` with POPULATION stats over G ≥ 2
rewards per prompt, broadcast to every token of the response; (2) PPO's
clipped surrogate `min(r·A, clip(r,1−ε,1+ε)·A)` per token; (3) the k3 KL
penalty `K = exp(d) − d − 1` with `d = log_ref − log_pi` (non-negative
sample estimator). `output[0] = −mean(L − βK)` over B·G·S. Perf shape
B=64, G=16, S=4096 — 4.19M tokens, 50 MB.

## Design

Three kernels (the #107/#108 skeleton plus a stats prologue):

1. **`grpo_stats_kernel`** — one block per prompt (32 threads, G ≤ 32):
   population mean and σ in fp64 via warp reductions, then thread 0 writes
   all G advantages. The `+1e-8` guard handles the flat-rewards case
   (σ = 0 → A = 0, loss = −βK only).
2. **`grpo_token_kernel`** — thread per token: index decomposition
   `[b,g,s]` from the flat id (g = (i/S) % G, b = i/(G·S)), advantage
   gather from the fp64 A table, `r = __expf(logpi − logpi_old)` (statement
   domain ±16), clip, `min(r·A, rc·A)`, `K = exp(d) − d − 1` (d domain ±16),
   fp64 per-thread accumulation → block partials.
3. **`grpo_final_kernel`** — single block folds, negates, scales.

## Development with failures

None — single pass. Design notes:

- **Population vs sample σ** — the statement's σ divides by G, not G−1.
  With G=2 the two differ by √2 — the flat-rewards and g2 cases pin the
  choice (a sample-σ implementation fails the example arithmetic).
- **The k3 estimator is evaluated in the FORWARD direction only** — no
  derivative trick needed (the challenge is inference of the scalar loss),
  so `exp(d) − d − 1` in fp32 with the ±16 domain guarantee is exact enough.
- **Index decomposition correctness**: the [B,G,S] flat layout means the
  advantage index is `b·G + g` — deriving g from `(i/S) % G` and b from
  `i/(G·S)`; a transposed layout assumption would scramble which group's
  advantage multiplies which token (the g2 case with distinct per-group
  advantages would catch it, as would the example).

## Verification

- `harness/specs/grpo-surrogate-loss.cu`: statement example (−0.175632),
  flat rewards (σ=0 guard), zero β (pure surrogate), minimum group G=2,
  logit extremes at ±16 (magnitudes ~2e11 — finite per the domain guarantee),
  moderate, perf shape (near-zero scalar 7.7e-5 — the fp64 accumulation
  carrying a 4M-term cancellation) — all PASS at 1e-4 + 1e-4·|want| against
  a CPU double reference.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at B=64, G=16, S=4096, best of 5:

| variant | time | throughput |
|---|---|---|
| stats + token partial + final | **0.261 ms** | 193 GB/s effective |

50 MB streamed in 0.26 ms — 83% of the DRAM streaming peak, the small gap
being the fp64 advantage gather and the extra arithmetic vs #107's pure
stream. Three launches ≈ 75 µs overhead; the stats prologue is 64
single-warp blocks (negligible).

## Teaching pass

- **GRPO = PPO + two normalizations.** The token-level math is exactly
  #107's clipped surrogate; the new content is the group statistics (a
  per-block prologue) and the k3 penalty (one extra exp per token).
  Composition of primitives — the session's recurring theme — turned a
  three-equation paper algorithm into a 20-minute solve.
- **Population σ (÷G) is load-bearing at G=2.** Sample σ (÷(G−1)) inflates
  advantages by √2 and shifts the loss by the same factor; with the
  example's hand-checkable −0.17563, any σ convention error is immediately
  visible. Constraint examples exist to pin exactly these choices.
- **k3 is the cheap KL**: `exp(d) − d − 1` needs one exp and is
  non-negative by convexity — vs the full KL's two logs and a ratio. The
  DeepSeekMath paper's framing ("sample estimator") is the hint that it's
  a per-token Monte Carlo term, not an expectation — no cross-token
  reduction inside a group beyond the final mean.
- **Flat-index decomposition is the new layout trap surface.** [B,G,S]
  with a per-(b,g) constant broadcast — the g/b extraction from the flat
  token id must match the tensor's memory order; writing the index math as
  `g = (i/S) % G` (not `i % G`) is the difference between correct and
  silently-scrambled advantage assignment.

## Efficiency sweep round 7 (2026-12-05)

Baseline re-measure: **0.2583 ms** (bench.cu at B=64, G=16, S=4096).
Pathology: two per-call `cudaMalloc`/`cudaFree` pairs (adv + partials).
Fixed with cached static buffers grown on demand. Re-bench: **0.2543 ms
(-1.5%)**. CUDA harness bar PASS.
