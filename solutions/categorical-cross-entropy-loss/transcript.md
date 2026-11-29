# Transcript — Categorical Cross-Entropy Loss (LeetGPU #25, medium)

## Goal

LeetGPU challenge 25: mean over N rows of `logsumexp(logits[i,:]) −
logits[i, true_label[i]]`, with max-subtraction for numerical stability
(the reference computes it exactly that way). logits (N,C) fp32 row-major,
labels int32. Perf shape N=10000, C=1000 (10M logits, 40 MB). Tolerance
atol=rtol=1e-5. Out buffer pre-zeroed. Signature:

```c
extern "C" void solve(const float* logits, const int* true_labels, float* loss, int N, int C);
```

## Design

One block (256 threads) per row: two shared-memory reductions per row —
row max, then sum of shifted exps (`__expf`) — thread 0 folds the partials,
applies `logsumexp = mx + log(sum)`, and `atomicAdd`s the row loss into the
global accumulator; a final 1-thread kernel divides by N.

Stability detail: `__expf(x − mx)` never overflows because x ≤ mx; the
reference does the same shift, so the two computations agree closely.

## Development

### Variant benchmark (bench.cu, GB10 sm_121, N=10000, C=1000)

```
$ ./harness/perf.sh categorical-cross-entropy-loss
CCE-loss variants on GB10: N=10000 C=1000
v0 one-thread-per-row                      0.6977 ms     57.3 GB/s
v1 one-warp-per-row (solution)             0.2350 ms    170.2 GB/s
v2 one-block-per-row                       0.2038 ms    196.3 GB/s
```

- **v0 thread-per-row**: a serial 1000-element loop per thread with two
  passes — 3.4× slower than the winner. ILP exists (independent exp adds)
  but each thread's two loops serialize its loads.
- **v1 warp-per-row**: 3× over v0 (32 coalesced streams per row), but only
  32 threads work per row while N·C/row-bytes allows more.
- **v2 block-per-row**: **winner at 196 GB/s** — 256 threads per row give
  the memory system more outstanding loads per row; N=10000 blocks is ample
  parallelism for 48 SMs.
- Swap v1 → v2 as solution.cu, re-verify:

  ```
  $ ./harness/test.sh categorical-cross-entropy-loss
  == categorical-cross-entropy-loss
  PASS
  ```

- Tensor cores / float4: not applicable — the row reduction is
  max/sum-exp shaped, not a contraction; float4 over the row is possible
  but the two-pass structure (max must complete before exp) already
  saturates at 196 GB/s ≈ 72% of practical peak. Recorded as considered.

## Verification

```
$ ./harness/test.sh categorical-cross-entropy-loss
== categorical-cross-entropy-loss
PASS
$ ./harness/multiarch.sh categorical-cross-entropy-loss
== categorical-cross-entropy-loss: sm_90 OK
== categorical-cross-entropy-loss: sm_100 OK
```

Harness: shapes (1,1) [single logit → loss 0], (1,4), (4,8), (100,50), and
the perf shape (10000,1000); labels uniform in [0,C); CPU reference in
double with the same max-shift; tolerance 1e-4 + 1e-5·|ref|.

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10.

## Teaching pass

- Two-pass row reduction (max, then exp-sum) is the numerically stable
  logsumexp; fusing them (single pass with running max + rescaling) is the
  online-softmax trick (T36) — worth it when the row is huge; at C=1000 the
  two-pass structure already streams at 72% of peak.
- Grid granularity: match threads-per-unit-of-work to the row length. The
  same problem shape made warp-per-row right for N=10000-wide matvec rows
  and block-per-row right here — the difference is that this kernel does
  TWO passes over each row, doubling the benefit of more threads per row.
- A single `atomicAdd` per row into one float over 10000 rows is negligible
  contention; the 1-thread finalize keeps the mean semantics out of the
  hot loop.

## Vectorization round (audit 2026-11-29)

- **Before**: block-per-row scalar reads over C (max pass + exp-sum pass).
- **After**: float4 row reads when `C % 4 == 0` (row bases 16B-aligned); both passes
  vectorized (4-way fmax / 4x __expf per load); scalar fallback. C=1000 is %4? 1000%4=0 ✓.
- **Bench** (N=10000, C=1000, 20 iters): scalar **0.179 ms** (223 GB/s) → float4
  **0.160 ms** (249 GB/s) — **1.12x**, and the f4 path reaches the GB10 DRAM streaming
  peak that the scalar path fell just short of.
- **Note**: the label lookup `lg[labels[row]]` becomes `lg4[labels[row]>>2].x` in the f4
  path (component .x of the group holding the label — valid because C%4==0 keeps groups
  aligned within the row and labels < C).
- **Checklist**: vectorized I/O ✓ (float4, C%4 gate); smem two-stage reductions ✓
  (pre-existing, the measured winner over warp-per-row); coalescing ✓.
