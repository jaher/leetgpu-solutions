# Speculative Tree Attention — Mojo (LeetGPU #132, hard)

Target: `python3 harness/test_phase2.py mojo speculative-tree-attention`
(mojo.py wrapper runs `speculative_tree_attention.mojo`, which
self-verifies each case against an fp64 host reference)
Result: **PASS, all 5 cases** (statement example, T=1, chain, star,
moderate 16/128/8/64).

## Design

`treeattn_kernel` — thread per (i, h, d) with deterministic
redundancy (the flash-decoding pattern): every thread recomputes ALL
scores in both passes (max over the P context positions then the
chain; then z + the V contribution of THIS thread's lane d), re-walks
the chain per pass, and writes one output feature. No local arrays
(InlineArray unavailable in Mojo 1.2) — the chain is walked as a
sequence, not materialized. fp32 I/O, fp64 accumulation; chain walk
guarded by `steps < T` against cycles.

## Debugging story

- First run failed the statement example with got [1.0, 2.0, 2.3395]
  vs want [1.6605, 1.3395, 1.4011]: the walk started at
  `p = parents[i]`, dropping node i itself. The spec's chain is
  [i, parents[i], ...] — node i attends to ITSELF (that's the whole
  point of verification attention: the draft token's own KV counts).
  Fix: start both walks at `p = i` (the Triton kernel added i to the
  membership bitmap explicitly; the Mojo sequence walk just begins at
  the node).
- `chains[i * (t_n + 1)] = i` → Int→Int32 implicit-conversion error in
  the host reference; `Int32(i)` at the store.
- Device output buffer zero-filled via a copied host buffer (device
  buffers are uninitialized — standing rule).

## Notes

- The (i, h, d) redundancy is O(D) score recomputes per thread; at
  moderate shapes (16·8·64 = 8192 threads, 128+chain ≤ 144 keys, D=64
  dots each) this is ~75M fp64 FMAs — trivial for the GB10.
- Host reference builds chains into a (T, T+1) host buffer with a
  per-node length table (host buffers CAN be dynamically indexed —
  only device-side per-thread arrays are the constraint).
- Statement example verified exactly.
