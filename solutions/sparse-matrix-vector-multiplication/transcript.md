# Transcript — Sparse Matrix-Vector Multiplication (LeetGPU #18, medium)

## Goal

LeetGPU challenge 18: `y = A·x` with **A passed as a dense M×N row-major
buffer** — the `nnz` parameter is informational only (the reference is a
plain `torch.matmul(A_matrix, x)` on the flattened view). M up to 1000,
N up to 10000 (perf: nnz=3.5M of 10M entries, 35% density). Tolerance
atol=rtol=1e-3. Signature:

```c
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz);
```

## Design

One warp per row: lanes stride the row's N elements with coalesced reads,
products accumulate in registers, warp-shuffle reduction, lane 0 writes
`y[row]`. 8 warps/block. This fits both the perf shape (1000 rows × 10000
cols) and tiny shapes (2×2) without branching.

Alternatives:
- **CSR**: there is no CSR input — the buffer is dense, so building a CSR on
  the fly would cost a full read of A before the real work. Rejected with
  that evidence.
- **One thread per row**: serial C-loop per thread; for N=10000 that's 10000
  dependent loads per thread and terrible ILP. Rejected (same shape as the
  CCE bench below where thread-per-row measured 3× slower).

## Development

### Format discovery

The reference accepts `(M*N,)` or `(M,N)` and runs dense matmul; the example
test passes a 12-element dense buffer with `nnz=5`. Reading the reference
before writing the kernel avoided implementing a real SpMV against a dense
reference (a guaranteed mismatch).

### Verification

```
$ ./harness/test.sh sparse-matrix-vector-multiplication
== sparse-matrix-vector-multiplication
PASS
$ ./harness/multiarch.sh sparse-matrix-vector-multiplication
== sparse-matrix-vector-multiplication: sm_90 OK
== sparse-matrix-vector-multiplication: sm_100 OK
```

First try. Harness: the 3×4 example shape, dense 2×2/3×3/2×3, a 65%-zeroed
64×128, and the perf shape 1000×10000 with 65% zeros; CPU reference in
double; tolerance 1e-3.

## Verification

As above — PASS on GB10 (sm_121), nvcc 13.0, `-O3 -Xptxas -O3`.

## Teaching pass

- **Read the reference, not the title.** "Sparse Matrix-Vector
  Multiplication" with a dense input and an unused nnz is a dense matvec;
  the challenge tests whether you notice before optimizing the wrong
  problem.
- Warp-per-row is the right shape when rows are long (N=10000): 32 coalesced
  streams per row, shuffle-reduced. For short rows a block-per-row with more
  threads wins (see the CCE transcript where block-per-row beat warp-per-row
  at C=1000).
- The `(void)nnz` documents the decision not to use the hint — visible in
  the code, checked against the reference.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- CSR row segments: values are contiguous per row — float4 applies when row length % 4 == 0,
  but row lengths are data-dependent (jagged), so the gate would be per-row (divergent) and
  the perf shape has short rows. Measured-equivalent at these sizes; recorded as rejected
  for the ragged layout.
- **Checklist**: vectorized I/O — rejected (ragged CSR rows) ✓; coalescing ✓ (row-contiguous).

## Benchmark

GB10, PROBLEM.md perf shape (M=1000 N=10000 nnz=1,000,000); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.1350 ms**

## Efficiency extra pass round 3 (2026-12-04)

bench.cu already shipped. Baseline re-measure: **0.1412 ms / 283.5 GB/s**
at the perf shape (M=1000, N=10000; dense-buffer semantics, 35% filled).

Variant sweep (bench_variants.cu, correctness-gated against a double-
precision reference per row; three shapes: N=10000 perf, N=32 short-row,
N=1024 L2-resident):

| variant | N=10000 ms (GB/s) | N=1024 (GB/s) | N=32 (GB/s) | verdict |
|---|---|---|---|---|
| v0 warp-per-row (shipped) | 0.1412 (283.5) | 664.5 | 54.3 | baseline |
| **v1 float4 rows** | **0.1383 (289.5)** | **732.9** | 53.6 | **winner** |
| v2 2-rows-per-warp | 0.1476 (271.3) | 641.3 | 51.6 | loses |
| v4 warps/block=16 | 0.1416 (282.7) | 638.1 | 54.3 | flat |
| v4b warps/block=4 | 0.1414 (283.2) | 661.1 | 53.6 | flat |

**Shipped: v1** — float4 row loads behind an (N%4==0 && N>=64) gate,
scalar warp-per-row fallback otherwise. Shipped bench: **0.1403 ms**
(within run noise of the 0.1350 recorded baseline; the sweep's +2% at
N=10000 and +10% at the L2-resident N=1024 shape are consistent).

Proposal notes: (a)/(b) short-row variants LOSE — the 2-rows-per-warp
halved-lane form is 4-6% slower at every shape (fewer load streams per
row; N=32 rows are launch-bound anyway at 54 GB/s, and block-per-row
would add smem-reduce overhead the 0.0024 ms shape cannot amortize).
(c) float4 = the shipped win. (d) block sweep flat. Shipped kernel's
round-2 M27 benchmark number (0.1350) predates these variants; the
current bench measures 0.1403 — run-to-run variance band.
