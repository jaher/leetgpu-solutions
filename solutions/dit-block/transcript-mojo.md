# Diffusion Transformer Block — Mojo (LeetGPU #116, hard)

Target: `python3 harness/test_phase2.py mojo dit-block`
(= `mojo solutions/dit-block/dit_block.mojo`, self-checked against an
fp64 host reference running the identical chain). Result: **PASS, 3/3
self-check cases** (B=1/T=4, B=1/T=1, B=2/T=64).

## Kernel layout

Eight kernels mirroring the Triton pipeline, with the packed-buffer
offsets applied up front (comptime constants OFF_QKV_W etc.) — the
missing-offset bug class from the Triton version avoided by design:

- `modrow_kernel` (SiLU(c)·W_ada[o] + b_ada[o]),
- `ln_kernel` ×2 (off_alp/off_gam Int32 args wrapped in Int() at use
  sites — the Int32/Int conversion lesson),
- `gemv_kernel` (h@W^T + b, reused for W_qkv and W_fc1 via w_off/
  b_off/IN args),
- `attn_kernel` (thread per (bt, head), 3-pass full-T softmax),
- `projadd_kernel` / `geluadd_kernel` (residual + gate fused).

## Notes

- GELU tanh via the exp identity (no tanh needed in Mojo either).
- The host reference runs the full chain in fp64 (~8 nested loops at
  B=2/T=64 — slow but exact).
- All device scalars Int32(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
dit-block --skip-cuda` →
`PASS dit-block (triton:PASS pytorch:PASS mojo:PASS)`.
