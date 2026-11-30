# Gated Attention — Triton (LeetGPU #147, hard)

Target: `python3 harness/test_phase2.py triton gated-attention`
Result: **PASS, all 5 cases** (fp64 torch-verified spec,
`harness/specs2/gated-attention.py`).

## Design

- `_gate_kernel[(M, ceil(DM/128))]` — G = X@W_g with W_g in (in, out)
  layout: `W_g[k, n]` at flat `k*DM + n` (NOT the transposed (out, in)
  row-major of the packed-transformer problems). Sigmoid in fp64.
- `_attn_kernel[(h·M,)]` — thread per (head, query row): the #53
  three-pass causal template (keys 0..i, KEEP j ≤ i), head column
  slices at `j*dk`, scale 1/√dk.
- `_mul_kernel` — output = head ⊙ sigmoid(G) elementwise.

## Bugs found and fixed

1. **W_g transposed**: the gate kernel loaded `W_g[n, k]` (the packed
   (out, in) habit from #74/#116) but this problem's formula is
   `X @ W_g` with W_g (d_model, d_model) in (in, out) order — the
   gate stage alone was off by 0.68 while the attention stage was
   exact, isolating it.
2. **Unmasked k-lanes**: the k-loop `range(0, DM, 64)` loads 64 lanes
   even when DM < 64 (dm=16 case) — the x load had NO mask and read
   out of bounds. Fix: `km = kv < DM` on both loads (the same
   byte-column-mask lesson as #89).

## Notes

- The gate is computed from the LAYER INPUT X, not from the attention
  output — an independent GEMM.
- Statement example verified to 6 decimals.
