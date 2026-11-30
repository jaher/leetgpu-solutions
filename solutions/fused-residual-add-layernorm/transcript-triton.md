# Fused Residual Add and LayerNorm with Saved Statistics — Triton
# (LeetGPU #143, hard)

Target: `python3 harness/test_phase2.py triton
fused-residual-add-layernorm`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-residual-add-layernorm.py`).

## Design

`_fused_kernel[(N,)]` — one program per row, all four outputs in one
pass: h = x + residual stored to residual_out, fp64 mean + biased var
(two passes over 1024-lane masked tiles, `where(cm, h−mu, 0)` before
squaring — the #131 masked-lane lesson applied), r = 1/√(var+eps)
stored, y = (h−mu)·r·gamma + beta.

## Notes

- The saved statistics (mean, rstd) ARE the extra outputs — the
  backward-facing contract distinguishes this from #144 (which
  consumed them) and #131 (which recomputed stats internally).
- The biased (population) variance, eps inside the sqrt after the
  mean.
- Statement example verified: y rows [−0.5773, −1.1547, 0.4227,
  0.8660] / [0, 0, 1, 0]; mean [2.5, 1]; rstd [1.1547, 316.2278]
  (the constant second row → r = 1/√eps).
