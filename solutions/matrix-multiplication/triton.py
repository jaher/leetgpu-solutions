# Matrix multiplication (LeetGPU #2) — Triton on the GB10 (sm_121).
# Upstream naming: C(M,K) = A(M,N) @ B(N,K); N is the contraction dim, K the
# output width. Mirrors the phase-1 regblock: 64x256 output tiles, fp32
# accumulate over K-tiles of 32, masked edges for arbitrary M/N/K.
# input_precision="ieee" is REQUIRED: tl.dot's default tf32 truncates the
# inputs to 10-bit mantissas and fails the upstream 1e-4 tolerance at
# N=6144 (max rel err ~3e3 vs the fp32 reference at the perf shape).
import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * N + rk[None, :]
    b_ptrs = b_ptr + rk[:, None] * K + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, N, BK):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < N), other=0.0)
        b = tl.load(b_ptrs, mask=(k0 + rk[:, None] < N) & (rn[None, :] < K), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BK
        b_ptrs += BK * K
    c_ptrs = c_ptr + rm[:, None] * K + rn[None, :]
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < K))


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, m: int, n: int, k: int):
    BM, BN, BK = 64, 256, 32
    grid = ((m + BM - 1) // BM, (k + BN - 1) // BN)
    _matmul_kernel[grid](a, b, c, m, n, k, BM=BM, BN=BN, BK=BK,
                         num_warps=4, num_stages=2)
