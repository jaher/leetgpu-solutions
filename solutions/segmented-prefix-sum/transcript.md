# Transcript — Segmented Exclusive Prefix Sum (LeetGPU #70, medium)

## Goal

LeetGPU challenge 70: `out[i]` = exclusive prefix sum WITHIN i's segment,
where `flags[i]=1` starts a segment (flags[0]=1 always). values fp32, exact
per the reference's double math, tol atol=rtol=0.001. Perf: N=50M, segments
of 256. Signature:

```c
extern "C" void solve(const float* values, const int* flags, float* output, int N);
```

## Design

The reference reduces the problem to a global exclusive scan minus segment
starts: `out[i] = gexcl[i] − gexcl[start(i)]`. Two stages:

1. **Global exclusive scan of values** — the stream-compaction v3 span
   machinery (≤512 blocks, span = ceil(N/512), shared `s_running`, block
   totals scanned by one block, span offsets applied). Produces `gexcl`.
2. **Segment resolve** — each thread walks backward from i to the nearest
   `flags[j]=1` and outputs `gexcl[i] − gexcl[j]`. Average walk 256 (perf
   shape), worst case O(span) per thread; memory-bound and correct for any
   flag pattern.

## Development

```
$ ./harness/test.sh segmented-prefix-sum
== segmented-prefix-sum
PASS
```

First try with the span design (carrying the stream-compaction lessons:
shared running counter, 512-block cap). Harness: N ∈ {1, 4, 16, 1000×seg7,
1000×seg256, 50M×seg256}; CPU reference resets the running sum at flags;
tolerance 0.001.

Variant exploration: a true **segmented scan** (one pass, carrying a flag
bit through the Blelloch tree — the CUB pattern) avoids the backward walk
but complicates every level of the tree with (value, has-start) pairs; at
256-average segments the backward walk reads ~256 cached floats per thread
vs the segmented scan's extra tree complexity. Recorded as the known
optimization (T38-family) with that trade. Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Segmented scan ≡ global scan − segment-start global values. The identity
  turns a segmented problem into a plain scan plus a gather — often the
  shortest path when the scan machinery already exists.
- The backward walk's cost is bounded by segment length; when segments are
  long (here 256) and cached, it's cheap. For adversarial flag patterns
  (one segment of length N) it degrades to O(N) per thread — the true
  segmented scan is the fix, noted above.
- Reusing the stream-compaction span machinery verbatim (including the
  shared `s_running` fix) is exactly the payoff of fixing bugs once.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Segmented scan: segment boundaries break contiguity (a 4-group would span segments);
  the scan machinery is smem-tree based as in prefix-sum.
- **Checklist**: vectorized I/O — rejected (segment boundaries) ✓; smem segmented scan ✓.

## Benchmark

GB10, PROBLEM.md perf shape (N=50,000,000 (~10% segment starts)); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**17.1367 ms**

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **15.1078 ms** (bench.cu at N=50M). Pathology:
per-call `cudaMalloc`/`cudaFree` of the 200 MB global exclusive-scan
scratch — large-buffer alloc/free synchronizes and dominated. Fixed with
the cached-workspace pattern. Re-bench: **6.6266 ms (2.28x)**. CUDA
harness bar PASS.
