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
