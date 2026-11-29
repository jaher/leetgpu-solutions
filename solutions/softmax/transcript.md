
## Online-softmax rewrite (CUDA-for-LLMs audit 2026-11-29)

- **Before**: 5-kernel naive pipeline (init max → atomicMax → init zero → exp-write →
  atomicAdd sum → divide). Every pass reads/writes global; the sum used a single global
  `atomicAdd` contended by all threads — the real bottleneck.
- **After** (book ladder: online statistics → block-per-row → warp shuffles → vectorization):
  1. pass 1: per-block online max+sum in one sweep (rescue `L *= exp(m_old − m_new)` when
     the running max moves), warp-shuffle tree + leaders-through-smem block reduction,
     one `(m, L)` partial per block;
  2. a single 256-thread block folds the ≤1024 partials with the same online composition,
     emits `m` and `1/L`;
  3. pass 2: `exp(x − m) · (1/L)` — one read + one write.
  2N reads total vs 3N; zero atomics; zero global contention.
- **Bench** (GB10, 100 iters, cross-checked old vs new: maxdiff 0.00):
  - N=500k (perf size): old **0.712 ms** (6 GB/s) → new **0.0256 ms** (156 GB/s) — **27.8x**
  - N=32M: old **48.5 ms** (6 GB/s) → new **1.96 ms** (137 GB/s) — **24.7x**
- **Why the old one was slow**: one global `atomicAdd` for the sum serializes ~N/32
  atomics onto a single address; DRAM bandwidth was irrelevant, atomic throughput was the
  ceiling (6 GB/s effective). The online structure removes every atomic.
- **Checklist updates**: online softmax ✓ (was NA — no softmax — now the core technique);
  warp shuffles ✓; block-per-chunk staging ✓; float4 in pass 2 not needed at 156 GB/s
  (SFU exp throughput binds next; ~1 elem/thread pass-2 is launch-bound at 500k).

## NaN-in-shuffle bug (edge suite catch, 2026-11-29)

- **Bug**: idle lanes (no elements) hold `m = -inf`; when the butterfly folds two -inf
  maxima, `mn = fmaxf(-inf, -inf) = -inf` and the rescue term `__expf(m - mn) =
  __expf(-inf - (-inf)) = __expf(NaN)` poisons L with NaN, which propagates through the
  remaining shuffle rounds even into lanes holding valid data.
- **Trigger**: N=1 (only lane 0 of warp 0 gets an element) — the harness's `single` case
  masked it (its exp sum lands on exp(0)=1 regardless), but the test suite's edge cases
  caught it.
- **Fix**: NaN guard in every fold — `L = (mn == -INFINITY) ? 0.0f : L*exp(m-mn) + Lo*exp(mo-mn)`
  (four fold sites: online_mL sequential + warp rounds, reduce_parts sequential + warp rounds).
- Also fixed a latent `stack-use-after-scope` in `tests/edge_specs/softmax.cu` (pointer
  arithmetic on a range-for loop-variable copy — found by building the edge suite with
  AddressSanitizer; rewritten as an index loop).
