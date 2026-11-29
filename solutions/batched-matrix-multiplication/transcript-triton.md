# batched-matrix-multiplication — Triton transcript

## Goal

LeetGPU #30 (medium), phase 2, Triton path: batched fp32 GEMM —
`C[b] = A[b] @ B[b]`, A (BATCH, M, K), B (BATCH, K, N), C (BATCH, M, N),
atol=rtol=1e-5. Perf BATCH=32, 256³.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

The fp32 GEMM kernel with the batch folded into grid dim 0 (the #57
fp16-bmm structure); `input_precision="ieee"` (fp32 inputs, 1e-5 —
the tf32 default fails); masked K/N tails for odd shapes.

## Development

First try passed (the #57 mask bug was already learned — the K/N masks
written correctly from the start).

## Verification

`python3 harness/test_phase2.py triton batched-matrix-multiplication`
→ PASS (5 cases incl. odd 5×63×65×33 and the 32×256³ perf shape, 1e-5
vs torch.bmm).

## Benchmarks (GB10, sm_121; BATCH=32, 256³ fp32, 20-run mean)

| variant | time | throughput |
|---|---|---|
| triton ieee 64×64×32 | 0.090 ms | 11.9 TFLOPS |
| pytorch bmm (cuBLAS) | 0.172 ms | 6.2 TFLOPS |
| CUDA regblock (phase-1 family) | — | ~6.3 TFLOPS (single GEMM) |

The ieee Triton kernel is ~2× cuBLAS's fp32 batched path at these tile
sizes — cuBLAS's bmm shapes less well at 256³ × 32 on sm_121.

## Teaching pass

- The #57 batch-fold structure transfers verbatim to fp32 (dtype and
  precision-flag changes only).
- ieee dot at 11.9 TFLOPS is ~2× the phase-1 CUDA regblock (6.3) —
  Triton's ieee lowering is stronger than the hand regblock here.

## Per-exercise suite

`tests/run_exercise.sh batched-matrix-multiplication` verifies this exercise across CUDA + all three phase-2 languages in one command (see TASK.md).
