# Fused QKV Projection with RoPE and KV Cache Update — Mojo
# (LeetGPU #115, medium)

Target: `python3 harness/test_phase2.py mojo
fused-qkv-rope-kv-cache-update`
(= `mojo solutions/fused-qkv-rope-kv-cache-update/
fused_qkv_rope_kv_cache_update.mojo`, self-checked against an fp64
host reference). Result: **PASS, 5/5 self-check cases** (statement
example, 1x8 GQA 2:1, 4x16 MHA D=2, 8x64, 16x128).

## Kernel layout

- `qkv_kernel` — thread per (b, n), fp64 fold over d_model of
  x[b,k]·W[k,n].
- `rope_scatter_kernel` — thread per (b, head, lane): flat decode
  b/hq/lane; both halves of the rotate-half transform via
  `lc = lane % half`, `lp = (lane + half) % D`, sign −1 on the low
  half; q head stored to Q_out, and for `hq < HKV` the k head rotated
  into `K_cache[(b*HKV + hq)*SM + pos]` and v scattered unrotated.

## Mojo 1.2 conventions applied

- `UInt64(smax)` cast for the RNG mod (Int rhs not convertible).
- Both kernels take the REAL B as an Int32 arg — the first draft had
  leftover 1024 scaffolding in the flat-index guards, which decoded
  b from a phantom batch count (statement case came back all zeros;
  fixed by passing B through).
- All device scalars `Int32(...)`; loop indices `Int(...)`.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-qkv-rope-kv-cache-update --skip-cuda` →
`PASS fused-qkv-rope-kv-cache-update (triton:PASS pytorch:PASS
mojo:PASS)`.
