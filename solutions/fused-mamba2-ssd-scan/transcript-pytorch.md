# Fused Mamba-2 SSD Scan — PyTorch (LeetGPU #154, hard)

Target: `python3 harness/test_phase2.py pytorch fused-mamba2-ssd-scan`
Result: **PASS, all 5 cases** (fp64 torch-verified spec, tol 2e-3).

## Design

Sequential scan per (b, h) with the (P, N) state as a fp64 tensor:
delta via the stable softplus, decay-then-update
(`S = S·decay + delta·outer(x_t, B_t)`), readout
`S @ C_t + D[h]·x_t`, silu gate, store per t. The python loop is
(batch·heads·seq) iterations with everything vectorized inside.

## Notes

- `torch.clamp(u, min=0) + log1p(exp(-|u|))` — the stable softplus;
  the plain log1p(exp(u)) overflows toward u = 30·... well, exp(30)
  is fine in fp64, but the stable form is the habit that survives the
  fp32 device path (exp(88+) = inf there).
- outer(x_t, B_t) materializes the rank-1 update as a (P, N) tensor
  — matches the state's shape exactly; no broadcast surprises.
- Statement example verified against the hand values.
