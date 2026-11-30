# INT8 KV-Cache Attention — Triton (LeetGPU #96, medium)

Target: `python3 harness/test_phase2.py triton int8-kv-cache-attention`
Result: **PASS, all 6 cases** (fp64 torch-verified spec,
`harness/specs2/int8-kv-cache-attention.py`).

## Design

Decode-phase MHA, single query per head, int8 KV cache with per-token
scales. Two kernels:

- `_scores_kernel[(H,)]` — one program per head, s-tiles of 128;
  fp64 dequant dot `Σ_d Q[h,d]·K8[s,d]·k_scale[s]` per s, per-lane
  fp64 running max (`m_i = tl.maximum(m_i, where(sm, acc*scale, -1e30))`,
  a (BLOCK_S,) vector — the scalar `tl.full((), ...)` variant hit
  "unsupported tensor index: constexpr[0]"), then a single
  `tl.max(m_i, axis=0)` store to `m_buf[h]`.
- `_pv_kernel[(H, ceil(D/32))]` — one program per (head, d-chunk of
  32): recomputes the score dot, folds `w = exp(score − m)` into both
  the denominator z and the chunk-local V-accumulator, final divide.
  Score recompute per pass — no score buffer, no atomics.

## Bugs found and fixed

1. **Chunked-q score bug (the important one)**: the first _pv_kernel
   loaded `q` with the chunk's 32 lanes and dotted that against the
   chunk's k-columns — each d-chunk computed scores from a *different*
   32-slice of the query. Verified by reproducing the kernel's exact
   math in torch: chunk c's output matched softmax over the
   32-slice-restricted dot. Fix: a full-D lane range (`BLOCK_FD=256`,
   masked) computes the score dot identically in every chunk; only the
   V-accumulator is chunk-local.
2. **Grid floor bug**: `D // BLOCK_D` launches 0 programs for D < 32
   (cases with D=4/8/16 left the 777 sentinel in place). Fix:
   `(D + BLOCK_D - 1) // BLOCK_D` — the store mask `offs_d < D` keeps
   overlapping lanes from the ceil round disjoint.
3. **Loop-carried type**: `z = 0.0` is fp32; folding fp64 `tl.sum`
   results into it trips the loop-carried-type assert. Fix:
   `z = tl.zeros((), dtype=tl.float64)`.

## Notes

- int8 loads: `.to(tl.float64)` after the masked load with `other=0`
  (int `0` is fine — it converts).
- `m_buf` is fp64, stored once by kernel 1, read by every chunk of
  kernel 2 (launch ordering guarantees visibility).
