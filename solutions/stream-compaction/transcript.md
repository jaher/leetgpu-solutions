# Transcript — Stream Compaction (LeetGPU #72, medium)

## Goal

LeetGPU challenge 72: keep elements `> 0`, order-preserving, into `out`
(pre-zeroed; the reference writes only `out[:k]`, the rest must stay 0).
Exact match (atol=rtol=0). Perf: N=50M, uniform [−1,1) → ~25M kept.
Signature:

```c
extern "C" void solve(const float* A, int N, float* out);
```

## Design (v3 — final)

Fixed-width block spans:

- At most **512 blocks**; block b owns the contiguous span
  `[b·span, min((b+1)·span, N))`, `span = ceil(N/512)`.
- **local_scan_kernel**: each block walks its span in 512-wide shared
  memory passes (Blelloch up/down-sweep), writes each kept element's local
  exclusive position into `pos[i]` (−1 for dropped elements), accumulates
  its span total into a `__shared__` running counter, and stores the total
  in `totals[b]`.
- **scan_small_kernel**: one block scans the ≤512 totals inclusively —
  `offsets[b] = totals[0]+…+totals[b]`, so span b's global offset is
  `totals[b−1]`.
- **scatter_kernel**: grid-stride; for `pos[i] ≥ 0`,
  `out[pos[i] + totals[b−1]] = A[i]`.

Three kernels, one launch each, works for any N by construction.

## Development — this problem took three designs

### v1: chunk scan + single-block partials scan (broken at 50M)

Reused the prefix-sum machinery: `flag_kernel` → `scan_chunk_kernel` over
N/512 chunks → `scan_small` over the chunk totals → `add_offsets` →
`scatter`. Passed N ≤ 1000, failed at 50M:

```
stream-compaction N=50000000: mismatch at [232710]: got 0, want 1 (err/tol = 1)
```

Root cause: 50M flags → 97657 chunk partials, but `scan_small` handles at
most 512 values. The partials array itself needed a multi-level scan.

### v2: recursive multi-level partials (worse — abandoned)

Built levels of partials until one fit a block, then applied offsets
top-down. Debug dumps (`/tmp/scdbg.cu`) showed inconsistent intermediate
values (`lvl1[100]=1298062` where ~26k was expected; `lvl0[453]=239`
unmodified by the apply). The level machinery had multiple interacting
index/bound bugs and the debug cost was outpacing the value — abandoned
with the evidence recorded.

### v3: fixed-width block spans (works)

Capping the block count at 512 (span grows instead) collapses the problem
to ONE level. Two further bugs found and fixed in v3:

1. **`running` was a per-thread register.** Each thread's copy never
   advanced past 0 (only thread 0's did), so positions in the second+ 512
   groups of a span were wrong. Fix: `__shared__ int s_running` updated by
   thread 0 and read by all after `__syncthreads()`.
2. **Bound mismatch in the earlier final-apply** (v1/v2 leftover): the
   final `add_offsets` was launched with `chunks` as the element bound —
   only the first `chunks` prefix entries got offsets. Fixed by bounding
   with N (moot in v3, but the diagnostic step mattered).

Final:

```
$ ./harness/test.sh stream-compaction
== stream-compaction
PASS
$ ./harness/multiarch.sh stream-compaction
== stream-compaction: sm_90 OK
== stream-compaction: sm_100 OK
```

Harness: N ∈ {1, 2, 5, 1000, 100k, 50M}; full-N comparison including the
unwritten tail (must remain 0); exact float equality.

## Variant exploration (per PERFORMANCE.md)

- **Warp-ballot + block-aggregate single pass** (T37-style: `__ballot_sync`
  per 32 elements, block scan of 8 warp totals, one atomic per block for
  the global order): fewer passes over the data but the global-order
  atomic serializes blocks and breaks determinism unless combined with a
  scan of block counts — i.e. the same machinery. The v3 structure keeps
  determinism by construction.
- **Device-wide atomically-incremented output counter**: fails order
  preservation (out positions would be race-ordered). Rejected on contract.
- Decoupled look-back (T38): deadlocked in the prefix-sum investigation
  (see that transcript); not retried here.

## Teaching pass

- **Cap the grid, grow the span** — the single most useful trick when a
  multi-level scan looms: one extra level of indirection in the design
  removes an entire level of scan machinery and its failure modes.
- The per-thread-register `running` bug is the shared-memory analogue of
  the reduction-seed bug from top-k: any value that must be visible across
  threads after a `__syncthreads()` must live in shared memory.
- Compaction = flag + exclusive scan + scatter. The scatter's global
  position is `local_pos + span_offset`; getting the offset lookup
  (`totals[b−1]`, inclusive scan) right is the whole game.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- **int4 reads**: the compaction structure is scan-bound (two-level Blelloch over flags);
  reads are 1-int-per-flag by construction of the scan stages. A float4/int4 read pass would
  need a separate wide-load + unpack stage that breaks the scan's coalesced flag layout.
- **Scatter writes**: output positions are data-dependent — no vectorizable contiguity.
- **Checklist**: vectorized I/O — rejected (scan structure + data-dependent scatter) ✓;
  smem scan ✓; warp shuffles n/a (Blelloch tree).

## Benchmark

GB10, PROBLEM.md perf shape (N=50,000,000); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**15.4239 ms**

## Efficiency sweep round 10 (2026-12-05)

Baseline re-measure: **13.1969 ms** (bench.cu at N=50M). Pathology: two
per-call `cudaMalloc`/`cudaFree` pairs — pos is a 200 MB scan buffer
(large-buffer alloc/free synchronizes and dominated). Fixed with the
cached-workspace pattern. Re-bench: **4.0902 ms (3.2x)**. CUDA harness
bar PASS.
