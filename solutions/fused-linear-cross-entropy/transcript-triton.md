# Fused Linear Cross Entropy — Triton (LeetGPU #129, hard)

Target: `python3 harness/test_phase2.py triton
fused-linear-cross-entropy`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec,
`harness/specs2/fused-linear-cross-entropy.py`).

## Design

- `_row_kernel[(N,)]` — thread per row: streaming over V in 128-tiles
  with the matmul fused into the stream (z[i, v-tile] = Σ_d X[i,d]·
  W[v-tile, d], fp64); pass 1 computes the row max and picks
  z[i, target] in the same loop; pass 2 accumulates Σ e^{z−max};
  part[i] = log(Σ) + max − z_target.
- `_mean_kernel[(1,)]` — single-program mean over the parts,
  fp32 scalar store to loss[0].

## Notes

- Numerically stable for logits in the hundreds (the max shift).
- V=2 minimum and N=1 edge work; zero-X rows give exactly log(V).
- Statement example verified: 0.8103092 (rows 0.8620 + 0.7586 over 2).
