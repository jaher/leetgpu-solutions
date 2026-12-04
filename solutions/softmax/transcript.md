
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

## Efficiency extra pass (2026-12-04)

bench.cu added (N = 500,000 perf shape + N = 1<<24). Baseline (shipped
3-launch design, workspaces malloc'd/freed per call): **0.1956 ms / 30.7
GB/s eff @ 500K; 0.9958 ms / 202.2 GB/s @ 16M**.

Baseline-discrepancy hunt (recorded for honesty): bench.cu measured the
shipped solve() at 0.1956 ms @ 500K while an identical-structure variant in
bench_variants.cu measured 0.0268 ms. Bisected by construction (events
outside the timed fn — no; warmup removal — no; rep distribution — uniform
0.20 ms; data distribution — no; allocation layout — no). Root cause: the
per-call cudaMalloc/cudaFree inside solve() costs ~0.17 ms in a process
whose allocator state is fragmented by the bench's 64 MB host buffer + H2D
(an allocator-state-dependent cost; a clean probe pays ~0.003 ms for the
same calls). The repo already has this lesson on record (2d-fft,
causal-attention: per-call cudaMalloc/Free costs more than the kernels) —
the softmax solve() predated it.

Variant sweep (bench_variants.cu, correctness-gated vs a CPU double-
precision softmax):

| variant | 500K ms (GB/s eff) | 16M ms (GB/s eff) | verdict |
|---|---|---|---|
| v0 shipped (3 launches + per-call mallocs) | 0.0268 (223.5, in-proc) | 0.8453 (238.2) | baseline-in-proc |
| v1 cached workspaces | 0.0189 (317.3) | 0.8372 (240.5) | wins |
| v2 cached + float4 pass1+pass2 | 0.0174 (344.0) | 0.8269 (243.5) | **winner** |
| v3 fused cooperative kernel | skipped — grid 62/1024 > SM co-residency capacity | | n/a |

**Shipped: v1+v2** — workspaces cached across calls (grown when nb exceeds
the cap), float4 in pass1 and pass2 (scalar fallbacks for N%4 != 0 / small
N). Shipped bench: **0.0206 ms / 290.7 GB/s eff @ 500K (9.5x over the
0.1956 bench.cu baseline), 0.8453 ms / 238.2 GB/s @ 16M (+15%)**.

Proposal notes: (b) true one-pass needs x resident (2 MB fits L2 — but the
two-pass design already gets pass-2's re-read from L2 at this size, so the
fused variant has nothing to save; at 16M x does NOT fit and a grid-sync
fused kernel is capped by SM co-residency (62 blocks needed > capacity) —
skipped with numbers). (c) float4 verified/added in pass1. (d) block sweep
covered by nb's 32-elt/thread formula + 1024 cap (the v0/v1 geometry).
(e) one-block-per-row is N/A — flat vector, not rows x cols.

Note: phase-2 venv (/tmp/p2env) missing on this box — triton/mojo legs
can't run (pytorch + CUDA PASS; CUDA harness bar PASS).
