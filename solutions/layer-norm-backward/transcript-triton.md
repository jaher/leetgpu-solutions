# Layer Norm Backward — Triton (LeetGPU #144, medium)

Target: `python3 harness/test_phase2.py triton layer-norm-backward`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec,
`harness/specs2/layer-norm-backward.py`).

## Design

- `_dx_kernel[(N,)]` — one program per row: mean/rstd are SAVED
  inputs (unlike RMSNorm backward #142, no recomputation); two passes
  over C in 1024-lane fp64 tiles (Σg, Σg·xhat), then
  dx = r(g − mean(g) − xhat·mean(g·xhat)).
- `_dgamma_kernel[(ceil(C/1024),)]` — column-chunk programs, strided
  row loop: dgamma_j = Σ_i dy_ij·xhat_ij (xhat from the saved stats).
- `_dbeta_kernel` — same structure, dbeta_j = Σ_i dy_ij (xhat-free).

## Notes

- The mean/rstd consistency matters: the spec computes them from x in
  fp64 exactly as the forward pass would save them (float32-rounded),
  so the solution reads the same values the reference uses.
- Statement example verified: dx row 0 exactly 0 (uniform dy row is in
  the span the normalization projects out), row 1 = ±0.7071;
  dgamma = [−2.7559, −0.4472, 0.4472, 2.7559]; dbeta = [2, 1, 1, 2].
