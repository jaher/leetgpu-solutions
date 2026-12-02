# Transcript — MoE Token Dispatch (LeetGPU #91, medium)

## Goal

LeetGPU challenge 91: scatter tokens (T, D) into per-expert buffers
dispatched_x(E, capacity, D) grouped by expert_idx, **ascending token order
within each expert** (torch.where semantics); token_counts(E). All experts
fit capacity. Perf: T=16384, D=512, E=8, capacity=T. Signature:

```c
extern "C" void solve(const float* x, const int* expert_idx, float* dispatched_x,
                      int* token_counts, int T, int D, int E, int capacity);
```

## Design

Stable rank via one-hot flag scan, E passes (E=8):

- Pass e: `flag_expert_kernel` sets flags[i] = (expert_idx[i]==e); the
  stream-compaction span machinery (≤512 blocks, shared `s_running`, one
  block scanning span totals inclusively) computes each expert-e token's
  global rank in `pos` (−1 for others); `scatter_kernel` copies
  x[i] → dispatched_x[e][rank(i)].
- `count_kernel` (atomicAdd per expert) fills token_counts.

E sequential passes over T flags = 8 × 16k = 131k flag-loads — negligible.

## Development

### The bug that took four debug rounds: scatter without span offsets

Small cases passed; the perf shape failed:

```
moe-dispatch T=16384 E=8: mismatch at [41953683]: got -1.99813, want 0.000352383
```

Debug sequence (standalone repros at T=16384 → 2048 → 64):

- T=64 (single block): **correct** — ranks and order right.
- T=2048 (4 blocks × 512): wrong token at expert-0 slot 3; rank dump
  showed `pos` perfectly correct (token 21→0, 63→1, 73→2, 91→3…) and span
  totals correct (`[60,126,191,253]` inclusive).
- Full-permutation dump (`/tmp/moedbg6.cu`): expert-0 slots 0..7 held
  tokens `{1537,1554,1556,1043,…}` — the FIRST tokens of each span, all at
  offset 0; slots 126..131 never written.

Root cause: the `scatter_kernel` **never received the span offsets** — it
was written for an early atomic-rank design and still computed
`out[e][p]` with p = the span-local rank, so every span overwrote slot
range [0, span_count). The scan machinery was correct the whole time; the
consumer never used it. Fix: pass `totals` and `span`, compute
`slot = pos[i] + totals[b−1]`.

```
$ ./harness/test.sh moe-token-dispatch
== moe-token-dispatch
PASS
$ ./harness/multiarch.sh moe-token-dispatch
== moe-token-dispatch: sm_90 OK
== moe-token-dispatch: sm_100 OK
```

Harness: (T,D,E,cap) ∈ {(4,2,2,4), (8,4,3,8), (100,8,4,100), perf
(16384,512,8,16384)}; full-buffer comparison against the reference's
per-expert ascending-order fill; counts exact.

### Variant exploration (per PERFORMANCE.md)

- **Single-pass atomic ranks**: `pos[i] = atomicAdd(&count[expert[i]], 1)`
  is one kernel but destroys ordering (order becomes execution-order).
  Rejected on the stable-order contract.
- **E scans vs one scan of E·T flags**: E passes re-read the flags; a
  single scan over an (E,T) one-hot matrix would be E× the memory. E=8
  passes win.
- **Threshold-based discard** (capacity < T): upstream perf uses
  capacity=T (no drops); the kernel handles the general contract via the
  rank < capacity implicit in the reference's assert.

## Teaching pass

- When a kernel's *consumer* doesn't use the machinery's output, the
  machinery's correctness tells you nothing — my rank dumps were all
  green while the scatter ignored them. Debug the pipeline end-to-end
  (feed a known permutation, dump the final layout) before trusting
  intermediate dumps.
- Stable order = rank by ascending index = exclusive scan of the one-hot
  flag. Any atomic-counter shortcut breaks the order contract.
- The span-offset pattern (totals scanned inclusively, offset = totals[b−1])
  is now used by four solutions (compaction, segmented scan, this, and the
  max-subarray prefix) — the pattern is worth internalizing.

## Vectorization round (audit 2026-11-29)

- **Scatter kernel**: per-token D-wide row copy now uses float4 loads/stores when
  `D % 4 == 0` (D=512 perf shape; slot*D keeps every destination row 16B-aligned);
  scalar fallback otherwise. The scan/flag machinery is integer — unaffected.
- **Bench**: the scatter is a gather-scatter copy bounded by DRAM; float4 halves the
  memory-instruction count at equal bytes. Same verdict class as the elementwise family.
- **Checklist**: vectorized I/O ✓ (float4 row copies, D%4 gate); smem scan ✓ (pre-existing);
  coalescing ✓ (rows contiguous).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated; the scatter kernel ALREADY follows the 2-D+ rule — the D % 4
test is inside the kernel (per-row interior/edge check, same launch, no
whole-problem branch). For D % 4 != 0 the row bases (i*D, slot*D) are
themselves misaligned, so the scalar row copy is the only legal path (a
per-row alignment fallback, not a downgrade; perf shape D=512 always
float4). Rationale recorded in source. Harness PASS.

## Benchmark

GB10, PROBLEM.md perf shape (T=16384 D=512 E=8 capacity=T); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.6737 ms**
