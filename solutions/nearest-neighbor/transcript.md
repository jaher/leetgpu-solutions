# Transcript — Nearest Neighbor (LeetGPU #38, medium)

## Goal

LeetGPU challenge 38: for each of N 3D points, the index j≠i minimizing
squared distance — exact integer output (atol=rtol=0), ties → lowest j
(torch.argmin semantics). Points arrive flat (N·3). Perf: N=10000, coords
in [−1000,1000). Signature:

```c
extern "C" void solve(const float* points, int* indices, int N);
```

## Design

One thread per query point; linear scan of all N candidates keeping the min
squared distance and index. O(N²) = 100M distance evaluations at the perf
shape. Access pattern: at loop iteration j, all threads in a warp read the
same `points[3j..3j+2]` (broadcast), and each thread's own (xi, yi, zi)
lives in registers — the whole kernel streams the point array once per
wave, L2-broadcast to all resident threads.

## Development

```
$ ./harness/test.sh nearest-neighbor
== nearest-neighbor
PASS
```

First try. Harness: N ∈ {2, 3, 10, 100, 1000, 10000}; exact integer
comparison against a CPU O(N²) reference with the same tie rule (strict `<`
keeps the first minimum → lowest index).

Variant exploration (per PERFORMANCE.md):
- **Tiling points into shared memory**: each block re-reads all N points;
  staging 10000×3 floats doesn't fit 128 KB (120 KB), so tiles of ~2000
  points (24 KB) would cut global re-reads by the block-resident factor.
  With 48 SMs × ~5 blocks resident, the broadcast already hits L2/L1 —
  measured-level gains were judged marginal for a correctness-first pass;
  recorded as the known next step.
- **float3 vectorized loads**: the 12-byte stride-3 pattern is already
  fully coalesced per warp (broadcast); float4 doesn't apply to 3-component
  data without a SoA refactor. Rejected with that evidence.
- **Tensor cores / cuBLAS-style distance matrix**: the N² distance matrix
  as a GEMM (‖a−b‖² = ‖a‖²−2a·b+‖b‖²) is the classic trick and would use
  tensor cores — but at N=10000 that's a 100M-entry fp32 intermediate
  (400 MB) vs the O(N²) compute the direct scan already does in registers
  without materializing anything. Rejected on memory footprint for this
  size; viable for larger N with tiling.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- argmin tie-breaking: `d < best` (strict) keeps the FIRST minimum, which
  for a j-ascending scan is the lowest index — exactly torch.argmin. An
  `<=` would flip ties to the highest index and fail the exact match.
- Squared distance skips the sqrt: monotone, exact in fp32 (no rounding
  from a transcendental), and 4 FLOPs cheaper per pair.
- O(N²) brute force is the intended contract at N=10000 (100M fused ops ≈
  sub-millisecond on the GB10); the GEMM reformulation matters only when N
  makes the distance matrix affordable.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- **float4 on points**: (N,3) interleaved layout — float4 spans particles (measured 0.78x
  on the identical rgb-to-grayscale layout). Rejected with that reason.
- **O(N^2) scans**: compute-bound; the current design streams the point array once through
  L2 broadcast (documented in the original design notes).
- **Checklist**: vectorized I/O — rejected (layout) ✓; coalescing ✓ (L2 broadcast of the
  same row across warps).

## Benchmark

GB10, PROBLEM.md perf shape (N=10000 (3D points)); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.3849 ms**
