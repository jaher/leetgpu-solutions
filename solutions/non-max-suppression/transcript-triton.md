# Non-Maximum Suppression — Triton (LeetGPU #117, hard)

Target: `python3 harness/test_phase2.py triton non-max-suppression`
Result: **PASS, all 8 cases** (fp64 torch-verified spec,
`harness/specs2/non-max-suppression.py`).

## Design

The survivor chain is inherently sequential ("a suppressed box never
suppresses anything itself"), so the split is:

- `_order_kernel[(N,)]` — parallel ranking: rank[i] =
  #{j : score_j > score_i OR (score_j == score_i AND j < i)}. This IS
  the stable score-descending order with ties by increasing index
  (matching `argsort(-s, stable=True)` in the reference).
- `_walk_kernel[(1,)]` — a single program loops r = 0..N-1: locates
  the owner box with rank == r via `tl.min(where(owner, offs, 2^31))`,
  and if unsuppressed stores keep[j] = 1 and suppresses all
  later-ranked unsuppressed boxes with IoU strictly > thr in one
  vector compare (fp64, clamped w/h, `area + jarea - inter`).
- The wrapper zero-fills keep first — "every entry of keep must be
  written" (the CUDA harness compares exact int32 vectors; a left-out
  box reads as nonzero garbage otherwise).

## Notes

- The first draft tried to interleave the walk's state machine with
  vector ops inline and got unwieldy; the clean split (rank parallel,
  walk scalar-in-one-program with vector IoU per step) compiled first
  try after the restructure.
- BLOCK_N = 32768 covers N ≤ 20000 in one vector.
- Case mix: statement example ([1,0,1,0,1,0] hand-checked), N=1,
  disjoint, identical boxes (only the top survives), equal scores
  (tie order), negative coords, clustered random (N=256), and
  threshold 0 (any overlap suppresses).
