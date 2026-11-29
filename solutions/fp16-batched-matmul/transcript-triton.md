# fp16-batched-matmul — Triton transcript

## Goal

LeetGPU #57 (medium), phase 2, Triton path: batched fp16 GEMM —
`C[b] = A[b] @ B[b]`, A (BATCH, M, K), B (BATCH, K, N), C (BATCH, M, N)
fp16 in/out with fp32 accumulate. atol=rtol=0.05. Perf BATCH=32, 256³.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

The fp16 GEMM kernel (#22) with the batch folded into grid dim 0:
`pid // m_tiles` decodes the batch, `% m_tiles` the m-tile. Bases
`b*M*K / b*K*N / b*M*N` are computed per program. fp16 tl.dot with
fp32 accumulate; masked K/N tails for odd shapes.

## Development

One mask bug: the B-tile load used `< N` for the k-index and `< K` for
the n-index (swapped) — failed exactly the cases where K ≠ N (2×2×3,
63×65×33) while square shapes passed. Fixed to
`(k0 + rk < K) & (rn < N)`.

Config sweep at the perf shape: 64×64×32: 45.6 TF; 128×64×64 w4: 46.0;
64×128×64 w4: **46.3 TFLOPS** ← kept; 128×128×64: 44.5.

## Verification

`python3 harness/test_phase2.py triton fp16-batched-matmul` → PASS (5
cases incl. odd 5×63×65×33 and the 32×256³ perf shape, 0.05 tolerance
vs torch.bmm).

## Benchmarks (GB10, sm_121; BATCH=32, 256³ fp16, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton 64×128×64 w4 | 0.023 ms | 46.3 TFLOPS |
| triton 64×64×32 (first) | 0.024 ms | 45.6 TFLOPS |
| torch.bmm fp16 native | 0.040 ms | 26.8 TFLOPS |
| pytorch .float() bmm — kept | 0.269 ms | 4.0 TFLOPS |

## Teaching pass

- Batched GEMM = flat GEMM + batch decode in the pid math; the
  per-program base offsets are the only new indexing.
- The swapped K/N mask passed all square test shapes — non-square
  cases in the spec are what make mask bugs loud.
- torch.bmm's native fp16 path (26.8 TF) is 1.7× behind the Triton
  kernel at these tile sizes.
