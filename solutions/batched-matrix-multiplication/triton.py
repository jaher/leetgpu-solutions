# Batched matrix multiplication (LeetGPU #30) — Triton on the GB10.
# fp32 GEMM per batch entry (batch folded into grid dim 0), ieee tl.dot
# (fp32 inputs, 1e-5 tolerance — the tf32 default fails).
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_tiles = (M + BM - 1) // BM
    batch = pid // m_tiles
    pid_m = pid % m_tiles
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_base = batch * M * K
    b_base = batch * K * N
    c_base = batch * M * N
    a_ptrs = a_ptr + a_base + rm[:, None] * K + rk[None, :]
    b_ptrs = b_ptr + b_base + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(k0 + rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(c_ptr + c_base + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          batch: int, m: int, n: int, k: int):
    BM, BN, BK = 64, 64, 32
    mt = (m + BM - 1) // BM
    grid = (batch * mt, (n + BN - 1) // BN)
    _bmm_kernel[grid](a, b, c, m, n, k, BM=BM, BN=BN, BK=BK, num_warps=4)
