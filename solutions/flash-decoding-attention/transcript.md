# flash-decoding-attention — transcript

## Goal

LeetGPU #141 (hard). Flash decoding: T decode queries (T ≤ 16) attend to
an S-long KV cache (S ≤ 131072) — full softmax (no causal mask). The
statement's split-KV structure: partial online-softmax states per KV
chunk, then a merge. Perf shape T=1, S=65536, H=32, D=128 — 0.54 GFLOP,
K+V = 2.15 GB streamed once.

## Design

Two kernels:

1. **`fd_partial`** — grid (nchunks, T·H), 256 threads. Per chunk:
   pass 1 computes each cache row's score (warp-per-row cooperatively
   over D, butterfly reduce, lane 0 writes smem) and takes the block
   max; pass 2 has every lane accumulate ALL rows for its feature
   subset c = j·32 + lane (8 register slots cover D=256) reading
   broadcast scores from smem; block-sum L. Outputs per-chunk
   (m, L, acc[D]) — acc at the chunk's own max scale.
2. **`fd_merge`** — one block per (t, h): global max over chunk m's,
   then rescaled accumulate `Σ acc_ck·e^{m_ck−M} / Σ L_ck·e^{m_ck−M}`
   per feature — the standard flash-decoding combine.

## Development with failures

1. **The first cut striped ROWS across warps in pass 2** (`r = warp; r
   += 8`) — every warp accumulated its own rows for the FULL feature
   range and all 8 warps wrote the same `dst[c]`: last-writer-wins kept
   only one warp's contribution per feature. Simultaneously, the L
   reduce fed 256 identical per-lane sums into a full block sum — 32×
   too large. Signature: outputs ≈ want/240 (collision loss ÷ L
   inflation). Fix: pass 2 lanes iterate ALL rows for their OWN features
   (each feature written exactly once), and only lane 0 feeds the L
   reduce.
   **Two compounding bugs in one failure: warp-striped work needs
   warp-partitioned OUTPUT slots, and identical-per-lane sums must not
   go through a 256-wide block reduce.**
2. No other failures — the merge kernel and the (m, L) rescale algebra
   are the #114/#148 patterns.

## Verification

- `harness/specs/flash-decoding-attention.cu`: statement example
  (hand-checked [3, 4; 3.4067, 4.4067]), single query/key (output = V),
  zero-Q (uniform attention), negative-only V, large scores (±6 inputs
  — the softmax-overflow trap), non-pow2 (T=3/S=100/D=24), 1K/2K/8K
  caches, perf shape T=1/S=65536 — fully-checked (t, h) pairs (all
  features) against a CPU double reference. Tolerance 1e-4 + 1e-4 rel
  (platform atol/rtol). All 10 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at T=1, S=65536, H=32, D=128, best of 5:

| variant | time | throughput |
|---|---|---|
| split-KV partials + merge (CHUNK=2048) | **9.32 ms** | **230 GB/s — at the DRAM wall** |

2.15 GB of K+V streamed once in 9.32 ms = 230 GB/s against the ~232
GB/s streaming peak (99%). The 0.54 GFLOP of attention rides along at
zero marginal cost — this kernel is pure bandwidth, and it's done. No
split-tuning left: CHUNK=2048 already gives 32 chunks × 32 heads = 1024
partial blocks, plenty of parallelism.

## Teaching pass

- **Flash decoding at long context is a bandwidth benchmark in
  disguise**: 0.54 GFLOP against 2.15 GB — arithmetic intensity 0.25
  FLOP/byte. The right "optimization" is streaming K+V exactly once
  with enough partial blocks to saturate DRAM; everything else is
  noise. 230 GB/s = the finish line.
- **Warp-striped iteration and warp-partitioned output must match.**
  Striped rows with full-range feature writes = silent overwrite;
  the correct pairings are (striped rows × per-warp feature slots +
  atomic/partial merge) or (all rows × per-lane feature partition).
  The latter is simpler and collision-free.
- **A block reduce over identical per-lane values multiplies by the
  block size.** If every lane of a warp (or every warp of a block)
  computes the same partial sum, feed exactly ONE copy into the tree —
  or gate with `if (tid == 0)`.
- **The L-inflation and overwrite bugs canceled partially** — got/want
  = 1/240 is not obviously "32× too big L" plus "1/8 of accs" — when
  two bugs interact, fix the structural one first (output slots) and
  re-measure before attributing the residual.
