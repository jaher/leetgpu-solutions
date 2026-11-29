# Split-KV Attention Reduction — transcript

## Goal
Merge Flash-Decoding partial outputs across KV-cache splits with the log-sum-exp trick:
partial_out (S,H,D), partial_lse (S,H) → output (H,D), where
`w_s = exp(lse - max_s lse)` and `output[h,d] = Σ w_s·o[s,h,d] / Σ w_s`.
Perf shape S=128, H=64, D=128 (2.1 MB read — tiny; correctness is the game).

## Design (shipped)
One block per head:
1. threads 0..S-1 load `lse[s,h]`; warp `__shfl_xor` butterfly + smem cross-warp gives
   `m_h = max_s lse`, broadcast via smem.
2. same reduction structure sums `w_s = __expf(lse - m_h)` (idle lanes contribute
   `exp(-inf - m) = 0` — no NaN since m is finite whenever any lse is finite).
3. one thread per d accumulates `Σ_s w_s · partial_out[s,h,d]` — consecutive d
   coalesce the (S,H,D) layout — and divides by the total.

## Development (failures and fixes)
- First draft had a placeholder index expression (`sid_h`) from a half-written layout
  thought — caught before compiling by rereading; the (S,H) layout index is `s*H + h`.
- No correctness failures: the spec passed on the first run, including the ±80 lse
  spread case (which overflows float without max subtraction), a single-dominant-split
  case with lse = -1e30 elsewhere, and non-pow2 dims (S=37, H=5, D=33).

## Verification
- `./harness/test.sh split-kv-attention-reduction` → **PASS**: statement example
  (hand-checked: head 0 equal lse → 50/50, head 1 ln3 vs 0 → 3/4-1/4), single-split
  identity, ±80 spread, dominant-split, odd dims, perf shape — double-precision
  reference, tolerance 1e-5.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral: reductions + streaming).

## Benchmarks (GB10, 2026-11-29, S=128 H=64 D=128, best of 5)
- **14.4 µs** (2.1 MB read + 32 KB write ≈ 148 GB/s effective). The merge is a
  rounding error next to the split kernels that produce its inputs; 64 blocks is a
  small grid but the problem is 2 MB.
- **Checklist**: coalescing ✓; warp shuffles ✓ (butterfly max/sum); smem ✓ (cross-warp
  partials + broadcasts); vectorized I/O — evaluated: output rows are D-wide (float4
  possible at D%4==0) but the kernel is 14 µs; tensor cores — NA (weighted average,
  not a matmul at these shapes).

## Teaching pass
- Flash-decoding's merge is the online-softmax rescaling step made explicit: per-split
  (m, L, o) triples combine with `m = max(m_s)`, `w_s = exp(m_s − m)`,
  `o = Σ w_s o_s / Σ w_s`, `L = Σ w_s`. Subtracting the max BEFORE exp is what makes
  it safe across splits with wildly different score magnitudes.
- Idle-lane hygiene in butterfly reductions: pad with the identity (-INFINITY for max,
  0 for sum) and the guards compose — `exp(-inf − finite) = 0` folds padded lanes out
  of the weighted sum automatically.
