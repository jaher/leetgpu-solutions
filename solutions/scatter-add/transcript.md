# Scatter Add — transcript

## Goal
`output[index[n]] += src[n, :]` for all n (torch `index_add_` along dim 0). The output
buffer arrives uninitialized — the reference zeroes it first, so the solve must zero it
before accumulating. Perf shape N=1M, D=128, M=50k (128M adds, 512 MB src read).

## Design (shipped)
Two kernels: (1) grid-stride zero of M*D; (2) one thread per (n, d) — coalesced src reads,
`atomicAdd` on `output[index[n]*D + d]`. fp32 atomics are exact per-op; accumulation-order
differences vs the CPU reference are within the 1e-4 tolerance.

## Development (variant measurement)
- **Row-threads variant** (one thread per source row, sequential D loop — fewer index
  reads, better src locality): measured **16.63 ms** at the perf shape — **0.41x** of the
  shipped design. The serial 128-deep dependent-atomicAdd chain per thread kills it
  (each thread queues 128 atomics on the same cache line; the (n,d) layout spreads the
  atomics across 128 lines and 128M threads' worth of ILP).
- **Shipped (n,d)-threads**: **6.77 ms** at N=1M D=128 M=50k. The atomic throughput on
  the 25.6 MB output (L2-resident-ish at 24 MB L2 + 16 MB SLC on GB10) is the roofline;
  src reads are fully coalesced.
- Hot-row case (1024 rows all landing on one destination, D=8): passed — max contention
  on 8 floats is exactly what fp32 atomics absorb.

## Verification
- `./harness/test.sh scatter-add` → **PASS** (example with explicit accumulation, the
  garbage-initialized-output requirement, no-receiver rows → zero, hot row, 9 cases).
- The harness spec deliberately fills the output with garbage before solve — catching any
  implementation that relies on platform pre-zeroing (this problem's reference zeroes
  internally).
- Multi-arch: compiles sm_90a/sm_100a/sm_121; runtime-verified on GB10.

## Benchmarks (GB10, 2026-11-29)
- (n,d)-threads (shipped): **6.77 ms**
- row-threads: **16.63 ms** (rejected — 0.41x)
- **Checklist**: coalescing ✓ (src reads); atomics ✓ (fp32, the correct primitive for
  index_add); vectorized I/O — evaluated: the scatter side is data-dependent (no vector
  grouping possible); the zero pass could take float4 but is <5% of runtime. Rejected as
  second-order.

## Teaching pass
- For index_add-shaped scatters, the thread-per-element layout beats thread-per-row by 2.4x
  precisely because atomics want parallelism, not locality — the opposite of the usual
  coalescing intuition. The serial per-row atomic chain is a latency problem disguised as
  a bandwidth problem.
- The uninitialized-output trap: torch's `index_add_` semantics include the zeroing when
  written as `output.zero_(); output.index_add_(...)` — a solve that assumes platform
  pre-zeroing silently accumulates onto garbage. The harness spec fills the output with
  garbage on purpose.
