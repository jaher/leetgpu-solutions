# Paged Chunked Prefill Attention — Triton (LeetGPU #145, hard)

Target: `python3 harness/test_phase2.py triton paged-chunked-prefill-attention`
Result: **PASS, all 10 cases, first try** (fp64 torch-verified spec,
`harness/specs2/paged-chunked-prefill-attention.py`).

## Design

`_paged_kernel[(total_q, num_q_heads)]` — thread per (query token,
head): seq s found by scanning cu_seqlens_q (last s with cu[s] ≤ i),
position p = L − n + (i − lo); two fp64 passes over the causal prefix
0..p (max, then z + V-accumulator), walking the paged cache per token:
blk = block_table[s, t // bs], cache row = (blk·bs + t%bs)·Hkv + g
with the GQA head g = h // (Hq/Hkv). Padding table entries and garbage
slots past context_lens are never touched (only 0..p gathered).

## Notes

- The row-offset formula is the whole problem: K_cache is
  (num_blocks, bs, Hkv, d) so the flat ROW of (t, g) is
  ((blk·bs + slot)·Hkv + g) — dropping the ·Hkv (or multiplying by
  d again) reads the wrong head/block. The PyTorch draft made exactly
  that element-vs-row error first (gather OOB assert), the spec
  reference had it too (empty-slice gather, silently (p+1, 0, d)).
- Scalar loop-carried `s` updated in a `for ss` scan with `if` — fine
  in Triton 3.8 as long as the carried type is stable.
- Grid (total_q, Hq) launches exactly the needed threads — no
  over-provision, no guards (the #132 lesson applied).
- Statement example verified: [[1.5, 1.5], [1.5, 1.5]] /
  [[2, 2], [1.6626, 1.6626]] (the reference prints exactly these).
