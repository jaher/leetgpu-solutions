# RMS Norm Backward — Triton (LeetGPU #142, medium)

Target: `python3 harness/test_phase2.py triton rms-norm-backward`
Result: **PASS, all 7 cases, first try** (fp64 torch-verified spec,
`harness/specs2/rms-norm-backward.py`).

## Design

- `_dx_kernel[(N,)]` — one program per row, three passes over C in
  1024-lane fp64 tiles: recomputed mean-square → r, dot = Σ g·xhat
  (g = dy·w), then dx = r(g − xhat·dot/C). Row-local, no cross-row
  reduction needed.
- `_dw_kernel[(ceil(C/1024),)]` — one program per column-chunk,
  strided row loop: dweight_j = Σ_i dy_ij·xhat_ij with the row stat
  r recomputed per row (a column thread re-walks the row's mean-square
  — O(N·C) redundant but deterministic; the CUDA reference blocks
  rows for the perf shape).

## Notes

- Loop-carried scalar accumulators typed `tl.zeros((), tl.float64)`
  (recurring lesson).
- Statement example verified: dx row 1 is ~[0, 0, 0, 1] (eps-scaling
  makes it 1e-5-scale for the zero entries — allclose 1e-3 covers it)
  and dweight = [3, −1, 1, −1].
- Zero-x case: r = 1/√eps, xhat = 0 → dx = r·g (large but finite),
  dweight = 0.
