# Attention with Sinks — Triton (LeetGPU #112, medium)

Target: `python3 harness/test_phase2.py triton attention-with-sinks`
Result: **PASS, all 7 cases** (fp64 torch-verified spec,
`harness/specs2/attention-with-sinks.py`).

## Design

StreamingLLM attention: query i attends key j iff `j <= i AND
(j < num_sinks OR j >= i - window_size + 1)`. One program per query
row, flash online softmax (m_i/l_i/acc, fp64) over the allowed key
range expressed as TWO disjoint segments — sinks `[0, min(ns, i+1))`
and window `[max(ns, i-ws+1), i]` — iterated with the rescale trick
between segments and tiles. The window lower bound is clamped to ns
(segment disjointness) and 0 (early rows).

## Notes

- `m_i`/`l_i` must be **scalars** (`tl.full((), ...)`): the initial
  draft used `(BLOCK_D,)` vectors and tripped
  `Cannot make_shape_compatible: incompatible dimensions at index 0:
  64 and 128` when folding the scalar `tl.max(sc, axis=0)` /
  `tl.sum(p, axis=0)` in. The accumulator stays a vector; m/l fold to
  scalars.
- Segment iteration via `for seg in range(2)` with an `if seg == 0`
  branch picking (lo, hi) — comptime-unrollable.
- `acc * alpha` with scalar alpha broadcasts fine.
- Case mix: statement example (identity Q/K, ramp V, ns=1 ws=2,
  hand-checked), M=1, ns=M (all-sinks = plain causal), ws=M (window
  covers everything = plain causal), ws=1 (self + sinks only), d=128,
  moderate M=512.
