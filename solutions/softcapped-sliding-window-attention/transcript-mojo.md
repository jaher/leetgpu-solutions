# Softcapped Sliding Window Attention — Mojo (LeetGPU #152, hard)

Target: `python3 harness/test_phase2.py mojo softcapped-sliding-window-attention`
(mojo.py wrapper runs `softcapped_sliding_window_attention.mojo`,
which self-verifies each case against an fp64 host reference)
Result: **PASS, all 11 cases** (statement example, single token, w=1,
w=3, w=4 cap=50, full-window, small-cap saturation, GQA, non-pow2,
MQA, moderate perf-like 16/4/512/64/w128).

## Design

`swa_kernel` — thread per (i, h) with h on the GRID's y dimension;
window [max(0, i−w+1), i]; fp64 two passes (max, then z +
per-feature V accumulation); tanh via `cap * (2/(1+exp(−2·sc/cap)) −
1)`; GQA g = h // (Hq/Hkv). fp32 I/O, fp64 accumulation.

## Debugging story (three bugs, all caught by the statement case)

1. **Statement-example fill overran the K/V buffers**: one
   `for x in range(12)` wrote q, k AND v — k/v have 6 slots. Bounds
   assert at index 6. Fix: separate 12/6 loops.
2. **Grid dims mix-up (the #145 bug again):** `h = block_idx.y` with
   the y dimension passed as `block_dim=(256, hq)` instead of
   `grid_dim=(..., hq)` — h was always 0, head-1 rows got head-0
   data. Fix: `grid_dim=((S+255)//256, hq), block_dim=256`.
3. **z accumulated inside the per-feature loop**: `z += w` sat in the
   `while e < D` loop, so z = D·Σw and every output was D× too
   small (odd features exactly halved at D=2 — the statement values
   exposed it immediately). Fix: `if e == 0: z += w` (each thread's
   feature-0 iteration adds the weight once; all features share the
   same score set by construction).

## Notes

- Device output zero-filled via a copied host buffer (standing rule).
- The tanh-exp form needs fp64 exp (available); the cap=50 and
  small-cap saturation cases pin the argument scaling.
- Host reference: per (h, i) score buffer sized i−lo+1, two-pass
  softmax — mirrors the spec reference exactly.
