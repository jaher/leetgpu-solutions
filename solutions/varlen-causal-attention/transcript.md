# Transcript — Varlen Causal Attention (LeetGPU #102, medium)

## Goal

Attention over packed variable-length sequences (no heads): Q/K/V (T, d)
with `cu_seqlens` (S+1) marking sequence boundaries. The query at global
index i (sequence s, local position p = i − cu[s]) attends to keys
cu[s] … cu[s]+p; standard softmax per row. tol 1e-4. Perf shape:
T=8192, S=32, d=64, lengths 128–384. The upstream comment notes a naive
(T,T) score matrix would be ~256MB — the whole point is exploiting the
packed structure.

## Design

Warp per query row with online softmax (the FlashAttention-lite pattern
from shared-prefix-attention #88's fallback path):

- Per block: cu_seqlens staged into dynamic smem once; 8 warps = 8 rows.
- Each row binary-searches its sequence in smem cu (S ≤ 32 → trivial),
  gets (seq_start, nkeys = local pos + 1).
- Lane owns d/32 accumulator floats; per key: lane-strided dot + warp
  shuffle reduce → score; fold into the running (max, sum, acc) with the
  exp-rescale trick; then normalize and write.
- Only the row's own sequence K/V is touched — no (T,T) matrix anywhere.

## Development

1. First build: PASS all 10 harness cases (len-1 sequence, single
   standard causal sequence, 16×len-1, mixed shorts, non-pow2 lengths,
   zeros, negatives, realistic 8-sequence mix, many-short+one-long).

2. Benchmark (GB10, perf shape):

```
v1 warp-per-row 8 rows/block (shipped)   0.5767 ms
v2 warp-per-row 16 rows/block            0.6066 ms
v3 warp-per-row + __ldg                  0.6070 ms
v1 vs v3 max diff: 0
```

- v1 kept: 8 rows/block beats 16 (more blocks resident), __ldg no help —
  the working set (2MB unique K + 2MB V) is L2-resident, so the
  read-only path adds nothing.
- Effective traffic 1.07GB (K/V re-read per row) in 0.577ms = 1.85 TB/s —
  above DRAM peak, confirming the kernel is served from L2; the ceiling
  here is L2 bandwidth, not DRAM.
- The block-per-sequence-tile design (register-blocked scores, #88 v17
  style) was considered but not needed: at 0.58 ms the kernel already
  outruns the L2 feed for this working set.

## Verification

```
$ ./harness/test.sh varlen-causal-attention
== varlen-causal-attention
PASS
$ ./harness/multiarch.sh varlen-causal-attention
== varlen-causal-attention: sm_90 OK
== varlen-causal-attention: sm_100 OK
```

## Teaching pass

- **Varlen packing = per-row sequence resolution**: the only new logic
  vs plain causal attention is mapping a global row to (sequence, local
  position) — a binary search over cu_seqlens, staged in smem, done once
  per row. Everything downstream is standard causal attention bounded by
  the sequence's own keys.
- **No (T,T) matrix**: scores exist only inside the warp's running
  (max, sum, acc) state. Memory use is O(T·d) for I/O plus O(1) scratch.
- **L2-resident working sets change the optimization target**: when the
  unique data (a few MB) fits in L2, re-reading it per row is nearly
  free and occupancy/shuffle efficiency dominate — the opposite of the
  #88 perf shape (36MB K/V), where staging and register blocking were
  everything.

## Vectorization round — evaluated (audit 2026-11-29)

- Warp-per-row lane-splits-d online-softmax (the correct structure per the
  attn-w-linear-bias register-pressure rationale). K/V rows are read lane-strided —
  scalar by design; a smem-staged float4 tile variant (softmax-attention style) is the
  follow-up if this problem's perf score ever matters. FA4 skip rule measured 0.94x and
  rejected (see attention-with-sinks).
- **Checklist**: vectorized I/O — evaluated, deferred (lane-split structure) ✓;
  online softmax ✓; causal masking ✓.
