# Transcript — Attention With Sinks (LeetGPU #112, medium)

## Goal

Causal attention with sink tokens and a sliding window: query i attends
key j iff `j <= i` AND (`j < num_sinks` OR `j >= i − window_size + 1`).
Softmax over the allowed keys; output = attn·V. Q/K/V (M, d) fp32,
tol 1e-5. Perf shape: M=5000, d=128, ns=4, ws=1024 (~1028 keys/query).

## Design

Warp per query row, online softmax over the allowed key set — which is
two disjoint segments:

1. **sinks**: `[0, min(ns, i+1))` — always visible (masked by causality
   for the first few queries),
2. **window**: `[max(ns, i−ws+1), i]` — clipped to not double-count
   sinks.

Both segments fold into the same running (max, sum, acc) triple with the
exp-rescale trick (`fold_key` device inline). Lane owns d/32 accumulators
(d ≤ 512); per key: lane-strided dot + shuffle reduce, exp fold, V
accumulate. Segment iteration means we never touch disallowed keys.

## Development

1. First build: PASS all 10 harness cases (upstream example with Q=K
   identity-like and V listed; single token; window=2; window=1 → only
   self+sinks; 64/100/255/512/1024-row cases; the perf shape as a
   correctness case).

2. Benchmark (GB10, M=5000 d=128 ns=4 ws=1024):

```
v1 warp-per-row 8 rows/block (shipped)   3.4037 ms
v2 warp-per-row 4 rows/block             4.4069 ms
v3 warp-per-row + __ldg                  3.8557 ms
v1 vs v3 max diff: 0
```

- 8 rows/block beats 4 (more rows share the K/V stream through L2; the
  2.5MB unique K and V are L2-resident, effective traffic 5.2GB in
  3.4ms = 1.5 TB/s — L2-served).
- __ldg: 13% slower (the read-only path doesn't help L2-resident data).
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Teaching pass

- **Sinks + sliding window = two disjoint visible segments**: the mask
  `causal & (sink | window)` decomposes into `[0, ns) ∪ [max(ns, i−ws+1),
  i]` — iterating segments directly avoids materializing or testing a
  mask per key, and the online-softmax rescale bridges the segment
  boundary exactly once.
- **The sink tokens stay in every row's softmax forever** — that's their
  role (attention sinks keep a stable probability mass location); the
  window bounds the per-query cost to O(ns + ws) instead of O(i).
- **Same fold helper for both segments**: one `__device__` inline covers
  both, keeping the rescale bookkeeping in exactly one place — the
  classic source of softmax bugs is duplicated fold logic.
- **tol 1e-5 forces careful rescaling**: the exp-rescale trick's
  accumulated rounding is the only numerical deviation from the
  reference's two-pass softmax; at 1e-5 the harness still passes because
  the rescale factors are exact powers of exp differences.

## FA4 skip-rule experiment — measured and REJECTED (audit 2026-11-29)

- **Attempted** (M20 from the Modular digest): keep the running max unless the new max
  wins by >8 (`m2 = score > m + 8 ? score : m`), saving the rescale `exp` when the max
  barely moves. Applied to the online-softmax fold in this kernel (and the same experiment
  ran on grouped-query-attention / paged-attention / varlen-causal-attention).
- **Bench** (5000x1024x128 attention, 50 iters, cross-checked maxdiff 1.7e-8):
  fmaxf baseline **3.493 ms** vs skip-rule **3.698 ms** — **0.94x (slower)**.
- **Why**: the rescale exp is not the bottleneck here (the kernel is memory-bound on K/V
  reads); the extra data-dependent branch adds warp-divergence and breaks the FMA-chain
  scheduling in the tight key loop. FA4's rule pays on Blackwell with tensor-core MMA where
  the softmax bookkeeping shares cycles with async MMA — not in a CUDA-core fold.
- **Decision**: reverted everywhere; recorded as OPT (evaluated, measured no-win) in
  TECHNIQUE_COVERAGE.md. The online-softmax structure itself stays (it is the core win).

## Deep optimization round (audit 2026-11-30)

CUDA (perf shape M=4096 d=128 ns=8 ws=1024, best of 5): the bench's v3
`__ldg` variant (2.96 ms) beat the shipped kernel (3.11 ms) consistently
in re-runs (the original audit's 3.86 reading was variance); promoted
`__ldg` into `fold_key` — **3.11 → 3.00 ms**, bit-identical (v1 vs v3 max
diff 0). rpb sweep re-confirmed 8 rows/block.

Phase-2 languages (M=4096, d=128, ns=8, ws=1024):
- **Triton** — fp64 flash state was the wall: 28.2 ms. fp32 throughout
  (spec tol 1e-3; measured 2.4e-7 vs the fp64 reference): **26.7 → 1.36 ms
  (20x)**. BLOCK_N/warps swept (32–128 × w2–w8, flat ±5%).
- **PyTorch** — fp64 (M, M) matmul 31.4 ms → fp32 chain **4.2 ms (7.5x)**,
  8.3e-7 error.
- **Mojo** — thread-per-(row, column) fp64 redundancy → fp32: the 50-rep
  perf slot (M=512, d=128) drops from ~57 ms/launch (fp64 binary wall
  4.75 s vs 1.96 s over 50 reps) — fp32 verified on all cases.
