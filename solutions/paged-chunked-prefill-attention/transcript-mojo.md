# Paged Chunked Prefill Attention — Mojo (LeetGPU #145, hard)

Target: `python3 harness/test_phase2.py mojo paged-chunked-prefill-attention`
(mojo.py wrapper runs `paged_chunked_prefill_attention.mojo`, which
self-verifies each case against an fp64 host reference)
Result: **PASS, all 5 cases** (min decode, fresh prompt, GQA decode
with partial trailing blocks, chunk after long prefix, mixed batch).

## Design

`paged_kernel` — thread per (i, h) with the h on the GRID's y
dimension: seq s by scanning cu, position p = L − n + (i − lo), two
fp64 passes (max; then z + per-feature V accumulation with the
deterministic-redundancy score recomputes), paged walk
blk = bt[s·MAXB + t // BS], row = (blk·BS + t%BS)·Hkv + g. fp32 I/O,
fp64 accumulation; chain-guard-free (parents strictly causal).

## Debugging story

- **Grid dims mix-up:** first launch passed
  `grid_dim=(tq+255)//256, block_dim=(256, hq)` while the kernel read
  `h = block_idx.y` — so h was ALWAYS 0 and only head-0 rows were
  written (the fresh-prompt case failed with zeros in the h=1
  half... and actually the i≥1 h=0 rows too, because block 0 covers
  i = 0..255 but h never varies). Fix:
  `grid_dim=((tq+255)//256, hq), block_dim=256`.
- `InlineArray[Int, NS]` as a parameter type is unavailable in Mojo
  1.2 (standing rule) — shapes now come from a `kind` selector with
  runtime-filled host buffers.
- `cacc += qlens[s]` — Int32 into Int `+=` rejected; `Int(qlens[s])`.
- comptime `hq` collided with the host-Q buffer variable `hq` —
  renamed the buffer hqb (compile caught it).
- Device output zero-filled via a copied host buffer (standing rule).

## Notes

- Statement-example-equivalent values covered by the fresh-prompt and
  mixed cases; the fp64 host reference mirrors the spec reference
  (two-pass softmax over the causal prefix through the block table).
- MAXB is a runtime arg (not comptime) — the table stride is
  s·MAXB with MAXB = max blocks over the batch, matching the spec's
  padding semantics.
