# Fused RMSNorm and W8A8 Linear — Triton (LeetGPU #149, hard)

Target: `python3 harness/test_phase2.py triton rmsnorm-w8a8-linear`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec
with exact int dots, `harness/specs2/rmsnorm-w8a8-linear.py`).

## Design

- `_quant_kernel[(M,)]` — fp64 RMS (eps 1e-6), y = x/rms·gamma,
  s = amax/127, q = clamp(floor(y/s + 0.5), ±127) as int32 (s=0 → 0).
  Round-half-up instead of half-even — the statement explicitly
  allows ±1-level boundary wiggle in the tolerance.
- `_dot_kernel[(M, ceil(N/64))]` — fp64 fold of the int products
  (exact: |q·W| ≤ 127·127·K < 2^53 for K ≤ 8192), dequant
  s_i·w_scale_j·acc in fp64, fp32 store. W passed as int8 (the
  uint8→int8 view round-trip keeps the tensor's signedness).

## Notes

- int64 matmul is not implemented on CUDA in torch 2.14 (the PyTorch
  version needed a per-row loop) — the Triton fold sidesteps that.
- Zero rows (s=0) → q=0 → output exactly 0.
- Statement example verified: q_0 = [127, −42, 0, 42], dots
  [127, −84, 1270], output rows [0.9045, −0.2991, 0.1809] /
  [0.5, 0, 0.4].
