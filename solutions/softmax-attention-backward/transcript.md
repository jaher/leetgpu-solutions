# Transcript — Softmax Attention Backward (LeetGPU #111, medium)

## Goal

Backward pass of single-head softmax attention given Q (M,d), K/V (N,d),
dO (M,d), with forward `S = Q·K^T/sqrt(d)`, `P = softmax(S)` over keys:

```
dV = P^T · dO
dP = dO · V^T
dS = (dP⊙P − P·rowsum(dP⊙P)) / sqrt(d)
dQ = dS · K
dK = dS^T · Q
```

fp32, tol 1e-4. Perf shape: M=8192, N=4096, d=128 — five contractions
(43 GFLOP) plus three M×N intermediates (134MB each).

## Design

Five contractions run through one register-blocked GEMM kernel (64×64
tiles, 4×4/thread, k-chunked smem staging — the grouped-gemm pattern)
with `transA`/`transB` flags covering the transposed accesses (P^T, V^T,
dS^T). The softmax is materialized in two cheap steps: the GEMM writes
the scaled scores S into the P buffer, then a block-per-row in-place
softmax (max / exp+sum / normalize — the min-p skeleton) converts it.
dS is a block-per-row elementwise pass computing `rowsum(dP⊙P)` and
writing `(dP⊙P − P·rowsum)/sqrt(d)`.

## Development

1. **FAIL 1 (shuffle-split softmax)**: first P kernel had lanes strided
   over KEYS while each lane held only a d-slice of q, then shuffled the
   partial dot across lanes — that mixes dots of DIFFERENT keys. The
   M=2,N=3 example produced uniform P (dV = 1/3 everywhere). The lane
   split must be over d for a fixed key, or each lane must own the full
   dot for its keys.

2. **FAIL 2 (lane-per-key, full-dot)**: rewrote with each lane computing
   the full 128-deep dot per key (no per-key shuffles) — correct but
   **85 ms** (worse!): a fully serial 128-FMA dependency chain per lane
   with no ILP, 4096 keys × 2 passes per lane.

3. **The right structure**: scores are a GEMM — compute them with the
   regblock kernel (1.4 ms) and run a separate coalesced rowwise softmax
   pass (~0.9 ms). Total P ≈ 2.25 ms.

4. Final benchmark (GB10, M=8192 N=4096 d=128):

```
v1 shuffle-per-key softmax:   full backward 30.74 ms  (P alone 23.6)
v2 lane-per-key full-dot:     full backward 85.29 ms  (P alone 78.1)
v3 GEMM + rowwise (shipped):  full backward  9.68 ms  (P alone 2.25)
   dV gemm alone:              1.47 ms
```

5. PASS all 9 harness cases (1×1 minimal, the 2×3 example, random
   3×2×4 … 100×255×50, plus a 512×512×64 mid-size); multi-arch sm_90/
   sm_100 compile OK.

## Verification

```
$ ./harness/test.sh softmax-attention-backward
== softmax-attention-backward
PASS
$ ./harness/multiarch.sh softmax-attention-backward
== softmax-attention-backward: sm_90 OK
== softmax-attention-backward: sm_100 OK
```

## Teaching pass

- **Softmax rows are a GEMM epilogue, not a warp dance**: for attention
  shapes, materializing S with a real GEMM and running a separate
  coalesced softmax pass beats any lane-split warp scheme by 3–12×. The
  extra 134MB round trip costs ~1 ms; the wrong parallelization costs
  20–80 ms.
- **Lane-split the REDUCTION dim, not the map dim**: a warp computing
  one dot with lanes owning d-slices (shuffle-reduce per dot) is correct;
  lanes striding over j while holding d-slices silently mixes different
  dots. When in doubt, each lane should own complete outputs.
- **Serial dependency chains kill ILP**: a lane computing a 128-deep dot
  with one accumulator has zero instruction-level parallelism; the GEMM
  kernel's 4×4 register blocking provides 16 independent chains.
- **The Jacobian is two row reductions away**: dS = P⊙(dP −
  rowsum(dP⊙P)) per row — one block-per-row pass computes both the row
  sum and the elementwise result from the already-materialized P and dP.

## Vectorization round (audit 2026-11-29)

- The backward pass is regblock-GEMM-bound (5 GEMMs + softmax + dS); the GEMM core already
  has smem tiles + register blocking. float4 on the GEMM staging is a further increment;
  the M x N materialization is inherent to the published backward semantics (P is needed
  by dV, dS, dK, dQ). Recorded as evaluated; the GEMM-stage vectorization is the follow-up
  if the perf score ever matters.

## M02 sweep (2026-12-02)

float4 global loads on the non-transposed GEMM sides (vec gates: !transA &&
K%4==0 for A, !transB && N%4==0 for B; transposed sides stay scalar): perf
shape (M=8192, N=4096, d=128) measures **31.219 ms vs the original 32.579 ms
— 1.04x**. KEPT: suite green (dQ fp64 probe worst err/tol 0.0010), real
measured win. Two edge/probe-caught fixes on the way: the B tile spans all
TILE k-rows (first loop only staged RB of them) and its column base must be
the block-level TILE base (per-thread col0 double-offset the columns —
the grouped-gemm lesson repeating).

## Efficiency sweep round 9 (2026-12-05)

Shipped solve() probed directly: baseline **27.3668 ms** (bench.cu
carries its own variant copies; the shipped kernel's round-4 vec work
measured 31.2 there). Pathology: THREE per-call `cudaMalloc`/`cudaFree`
pairs of 134 MB M x N score buffers — large-buffer alloc/free
synchronizes and dominated. Fixed with the cached-workspace pattern
(static triple grown on demand). Re-probe: **9.4158 ms (2.9x)** — the
largest single pathology win of the sweep rounds. CUDA harness bar PASS.
