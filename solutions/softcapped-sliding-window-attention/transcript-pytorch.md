# Softcapped Sliding Window Attention — PyTorch (LeetGPU #152, hard)

Target: `python3 harness/test_phase2.py pytorch softcapped-sliding-window-attention`
Result: **PASS, all 11 cases, first try** (fp64 torch-verified spec,
tol 1e-5).

## Design

Per head: full (S, S) score matrix via einsum, tanh-cap the whole
matrix, then one mask — `keep = (jj <= ii) & (jj > ii - w)` — filled
with −inf, row-softmax (dim=1: rows are queries), and `ww @ V[g]`
written to the head's output. No window-chunk machinery; the (S, S)
fp64 matrix is 128 MB at the perf-like case and the real one is
tensor-core territory anyway.

## Notes

- `masked_fill(-inf)` before softmax handles BOTH the causal and the
  window constraints in one shot; rows always have at least one
  unmasked entry (j = i is always in the window), so no NaN path.
- The inclusive window (`jj > ii - window_size`, i.e. j ≥ i−w+1) is
  the off-by-one trap — w=1 must reduce to output = V[g, i] exactly,
  which the w=1 case pins.
- fp64 throughout; the 1e-5 tolerance class (platform-tight for this
  kernel) is comfortable at fp64.
- Statement example matches: [[1, 2], [2.4171, 3.4171], [3.5829,
  4.5829]] for head 0.
