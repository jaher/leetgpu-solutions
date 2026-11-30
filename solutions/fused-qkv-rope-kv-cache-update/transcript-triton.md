# Fused QKV Projection with RoPE and KV Cache Update — Triton
# (LeetGPU #115, medium)

Target: `python3 harness/test_phase2.py triton
fused-qkv-rope-kv-cache-update`
Result: **PASS, all 5 cases** (fp64 torch-verified spec,
`harness/specs2/fused-qkv-rope-kv-cache-update.py`).

## Design

Two kernels:

- `_qkv_kernel[(B,)]` — one program per row b; output-column tiles of
  128 × k-chunks of 32: `acc += Σ_k x[b,k]·W[k,n]` in fp64 (W_qkv is
  (d_model, N) row-major so the dot walks W rows).
- `_rope_scatter_kernel[(B, H_q)]` — one program per (b, q-head);
  D-wide lane vector: rotate-half RoPE on the q head (store to Q_out)
  and — for `hq < H_kv` (GQA: Hq is a multiple of Hkv) — on the k
  head, scattered into `K_cache[b, hq, pos, :]`, plus the unrotated v
  head into `V_cache`. cos/sin read from `cos_sin_cache[pos[b]]`:
  lanes 0..D/2-1 are cosines, D/2..D-1 sines.

## Bugs found and fixed

1. **Only the low half was rotated**: the first draft computed
   `o1 = t·c − t_partner·s` and stored it to ALL D lanes — lanes
   ≥ D/2 must get the OTHER half of the transform,
   `o2 = t·c_{j−half} + t_{j−half}·s_{j−half}`. The statement example
   (D=2, position 1) made it obvious: got [0.5403, 0.0] instead of
   [0.5403, 0.8415]. Fix: per-lane c/s index `j % half`, partner lane
   `(j + half) % D` (explicit arithmetic, not xor — D need not be a
   power of two), and a sign flip on the low half only.
2. **S_max stride placeholder**: the cache row offset hardcoded 4096
   where S_max belongs — passed as a runtime arg.
3. Spec-side: the cos_sin_cache generator initially built an (S, 2)
   table instead of (S, D) (D/2 cosines then D/2 sines), and the v
   slice used head units instead of column units — both caught before
   they could mask kernel bugs.

## Notes

- The two-half form works for ANY even D (the statement example uses
  D=2).
- Cache preservation: only the (b, h, pos[b]) rows are written; the
  spec snapshots the caches pre-solve and compares the whole buffer.
