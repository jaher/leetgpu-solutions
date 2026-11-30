# Fused RoPE Causal Attention — Triton (LeetGPU #153, hard)

Target: `python3 harness/test_phase2.py triton fused-rope-causal-attention`
Result: **PASS, all 10 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-rope-causal-attention.py`, tol 1e-5).

## Design

`_rope_ca_kernel[(seq_len, num_q_heads)]` — thread per (query i,
head h): q rotated with table row i on the fly (rotate-half: lane j
pairs with (j+half)%D, freq j%half, sign −1 first half / +1 second),
two fp64 passes over the causal prefix j = 0..i (max, then z +
V-accumulator) with each key rotated per position row j in the loop;
GQA g = h // (Hq/Hkv); values NOT rotated; inputs untouched
(rotations live in registers).

## Notes

- The per-lane partner trick `(offs_d + half) % D` with
  `sgn = where(offs_d < half, -1, 1)` expresses rope(x)_d = x_d·c +
  x_pd·s·sgn in ONE vector expression — no separate first/second-half
  kernels (the #115 lesson applied: both halves rotate).
- Table rows are (S, half) — the freq index is `offs_d % half`, not
  offs_d (half ≤ D/2 lanes).
- The d=34 non-pow2 case pins the partner mod (BLOCK_D=64, D=34 →
  partner (j+17)%34 stays in-bounds and the D-mask kills the padding
  lanes).
- Statement example verified: weights [0.3775, 0.6225] (row 1) and
  [0.1863, 0.3072, 0.5065] (row 2) — output matches exactly.
