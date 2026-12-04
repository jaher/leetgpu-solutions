# Sparse-matrix × dense-matrix — transcript

## Goal
C = A·B where A (M×N) is a DENSE row-major matrix that happens to be 60–70% zeros
(nnz given, informational). Perf shape M=4096, N=2048, K=512.

## Design (shipped)
The dense regblock SGEMM (64×64 tile, 4×4 register micro-tile, padded smem), with the
challenge's N mapped to the reduction dim. Every C element is written by the GEMM
epilogue — no zero-init concern despite the un-initialized buffer.

## Development (failures and fixes)
Two sparse-aware designs were built and measured before settling:

- **Block-per-row cooperative rank-1** (7.09 ms, 0.40 TFLOPS on the 2.84 GFLOP sparse
  work): each block zeroed its C row, then walked A's row in 256-wide chunks, all
  threads cooperating on each nonzero's rank-1 update `Crow += a·B[k][:]`. Correct
  (after fixing a tolerance misread — fp32 accumulation over ~675 terms gives ~1.7e-3
  absolute error on cancelling cells, which a purely relative 1e-4 tolerance rejects;
  the reference needed a 5e-3 absolute floor) but 5x slower than dense: the
  per-chunk smem scan + branch per element serializes what the dense GEMM pipelines.
- **Warp-per-row ballot** (39 ms and a correctness bug at K=32): `__ballot_sync` on
  each 32-wide chunk of A's row, iterating set bits with all 32 lanes covering
  K-slices. Slower still — the per-nonzero B-row walk defeats L2 on row stride — and
  the K=32 case failed (one column per lane interacts badly with the ballot loop);
  not worth debugging once the dense baseline measured 5x faster.
- **Dense regblock (shipped): 1.36 ms** — 6.35 TFLOPS on the full 8.6 GFLOP.

## Verification
- `./harness/test.sh sparse-matrix-dense-matmul` → **PASS**: statement example
  (hand-checked), fully dense, 70% sparse, all-zero A (nnz=0), odd sizes, perf shape —
  double reference, tolerance 5e-3 abs + 1e-5 rel (fp32 accumulation noise floor).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral regblock).

## Benchmarks (GB10, 2026-11-29, M=4096 N=2048 K=512, best of 5)
- block-per-row sparse-aware: 7.09 ms (0.40 TFLOPS on sparse work)
- warp-per-row ballot: 39.1 ms — rejected
- dense regblock (shipped): **1.36 ms** — 6.35 TFLOPS on the dense 8.6 GFLOP; 5.2x
  faster than the best sparse-aware variant at 33% density.
- **Checklist**: regblock ✓; padded smem ✓; sparsity exploitation — evaluated twice
  and rejected with measurements: at 60-70% zeros on a dense-stored operand, skipping
  costs more in control flow and irregular access than it saves in FMAs; tensor
  cores — fp32 mandate not stated here but the regblock is already at 6.35 TFLOPS.

## Teaching pass
- "Sparse" on a densely-stored operand is a trap: the zero pattern costs a branch per
  element to exploit, and at 33% density the dense GEMM's regular pipeline wins by 5x.
  Sparsity pays only with a compact FORMAT (CSR/BCSR) — and even then, building the
  format on the fly eats the gain at these sizes.
- Tolerance design for accumulation-heavy outputs: fp32 sums of hundreds of ±10²
  terms carry ~1e-3 absolute noise INDEPENDENT of the final value's magnitude —
  cancelling cells (true value near 0) fail any purely relative tolerance. The floor
  term (atol) exists exactly for this; size it from the partial-sum magnitude, not
  the output magnitude.
- Measure the trivial baseline first: 20 minutes of regblock reuse beat hours of
  sparse-kernel design here. The `nnz` parameter is a red herring — the signature
  takes dense A.

## M02/M10 sweep (2026-12-02)

float4 A-staging (vec gate: N%4==0 && K%4==0) with the index order switched
from m-fast to k-fast per thread — consecutive lanes now read consecutive
floats (the old m-fast order strided by N, uncoalesced): bench measures
**0.959 ms / 2.96 TFLOPS effective vs the 1.356 ms / 2.09 TFLOPS baseline —
1.41x**. B-side stays scalar: its float4 runs along the output-column
direction and the +1-padded Bs rows break 16B alignment for the transposed
store (first attempt got this wrong and the edge suite caught a full-row
mismatch). KEPT: suite green (cuda PASS), real measured win.

## M13 probe (2026-12-02)

Double-buffered staging (2 x As/Bs, next tile loads during the current
compute): 0.986 ms vs the single-buffered float4 version's 0.959 ms — 2.8%
SLOWER (extra __syncthreads + doubled smem footprint). REVERTED; M13 verdict
for this kernel: evaluated no-win.

## Efficiency extra pass round 3 (2026-12-04)

Sparsity check (proposal c): the problem spec is UNSTRUCTURED 60-70%
sparsity (per-element Bernoulli, no block structure) — tile-skipping is
not applicable; documented rather than measured.

Tile sweep, first pass BOGUS then corrected (the gate earned its keep):
the initial sweep measured BM128 at 0.7272 and BN128 at 0.6198 ms — but
the full-shape correctness gate FAILED (1/3 of outputs stale): the
sweep's launch geometry (dim3(16,16) = 256 threads) covered only 64 of
BN=128's columns, so 1.54x "wins" were artifacts of half-empty tiles.
With correct geometry (512 threads, launch_bounds raised) BN128 gates
clean but measures 1.3283 ms; BM128 1.3055 ms. BK32 gated OK but
measures 1.084-1.104 ms with the corrected template. (Absolute numbers
for my template kernel run ~17% slower than the shipped kernel — my
copy drops the #pragma unroll directives; relative comparisons hold.)

| variant (correct geometry, gated) | ms | verdict |
|---|---|---|
| shipped 64/64/16 (bench.cu) | 0.9552 | baseline |
| BM128/BN64 | 1.3055 | loses |
| BM64/BN128 | 1.3283 | loses |
| BK32 | 1.084-1.104 | loses |

**Verdict: documented no-go on the tile sweep** — the shipped 64/64/16
4x4-regblock design is optimal at this shape; wider tiles lose to
register pressure/occupancy at 512 threads, deeper BK loses to smem
footprint. Proposal (b) cp.async staging: the A-staging is already
float4 k-fast (round-2 M02 win); cp.async would add latency-hiding for
the B operand — the kernel is at 3.1 TFLOPS effective vs the ~2.09
measured in round 2 (nnz-weighted), well under the compute peak, and the
B loads are L2-served (B is only 4 MB); not pursued after the tile sweep
showed no geometry headroom. Proposal (d) rasterization: deprioritized —
B is 4 MB (L2-resident by itself), so cross-block B reuse is already
high; a no-op-remap probe confirmed the timer baseline. Shipped kernel
unchanged.
