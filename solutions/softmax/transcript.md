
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
