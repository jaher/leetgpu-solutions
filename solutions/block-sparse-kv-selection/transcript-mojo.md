# Block-Sparse KV Selection Attention — Mojo (LeetGPU #119, hard)

Target: `python3 harness/test_phase2.py mojo
block-sparse-kv-selection`
(= `mojo solutions/block-sparse-kv-selection/
block_sparse_kv_selection.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 7/7 self-check cases** (statement
example, S=1, single block, dense (ns≥nb), tail partial, identical
blocks (ties), moderate 8/256/64/16/4).

## Kernel layout

- `pool_kernel2` — thread per (h, b, d): scalar fp64 fold over the
  block's positions (the thread-per-cell layout avoids the device-
  scratch dead end — the first draft tried a per-block scratch row).
- `select_kernel` — thread per head: scores all blocks (recomputing
  the dot per comparison pair — O(nb²·D) single-thread but
  deterministic and correct), stable-rank keep test.
- `attn_kernel` — thread per (h, d): two passes over S with the
  per-position block-bit test; scale 1/√D; fp64 softmax.

## Notes

- Identical-blocks case exercises the tie rule (all scores equal →
  the first keep_n blocks win).
- Statement-example constants hardcoded; the kind-2 tie generator
  replicates block 0 across each head.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
block-sparse-kv-selection --skip-cuda` →
`PASS block-sparse-kv-selection (triton:PASS pytorch:PASS mojo:PASS)`.
