# TurboQuant KV Cache Attention — Triton (LeetGPU #95, hard)

Target: `python3 harness/test_phase2.py triton turboquant-attention`
Result: **PASS, all 7 cases first-run after the formula rewrite** (fp64
torch-verified spec, `harness/specs2/turboquant-attention.py`).

## The formula (the whole difficulty of this problem)

The statement's prose mixes the encoder side (how K_idx/gamma/signs are
produced) with the scorer side. The CUDA harness is authoritative, and
after disentangling it the cell formula is — key side **UNROTATED**:

    scores[b,s] = Σ_d codebook[K_idx[s,d]]·(Q@Pi)[b,d]
                + (√(π/2)/D)·γ_s·Σ_d signs[s,d]·(Q@S_mat)[b,d]

Two projections of each query row (Q·Pi and Q·S_mat), one codebook
gather on the raw K_idx, and one residual term gated per key by γ_s.
The key vectors never appear; the quantized codebook entries pair
directly with Q·Pi and the signs with Q·S_mat.

## Kernel layout

- `_qproj_kernel` — launched twice (Pi, then S_mat): one program per
  query row b, `tl.arange(0, 256)` masked to D, fp32 inputs, fp64 dot,
  block store `tl.store(o_ptr + b*D + dd, o, mask=dm)`. (First attempt
  stored through a scalar pointer with a block value → "Value argument
  cannot be block type if pointer argument is not a block"; the fix is
  making the whole row a masked block store.)
- `_score_kernel` — one program per (b, 32-key tile). Codebook gather
  via `tl.load(cb_ptr + ki)` (global gather on the UInt8 indices),
  fp64 fold `acc = tl.sum(cbv*qp + scale*gm[:,None]*sg*qs, axis=1)`.

## Bugs found while pinning the formula

1. First kernel paired the codebook entries straight against Q (no
   projections at all). Manual Python computation against the harness
   cell formula showed the projections are query-side: Q@Pi and
   Q@S_mat, with the key side untouched.
2. The spec reference initially folded the residual term against QP
   as well (MSE/RES both from QP) — ref-vs-kernel mismatches looked
   like kernel bugs but were spec bugs.
3. `TQ_SCALE` was √(π/2) without the /D: the D=64 gamma≠0 case came
   back 64× too large, which is what finally isolated the scale as
   per-case √(π/2)/D.

## Notes

- `scale` is a runtime scalar arg (per-case D), not a comptime constant.
- gamma enters as `gm[:, None]` broadcast over the d-axis of the tile.
- No NaN hazards; outputs fp32, accumulation fp64.
