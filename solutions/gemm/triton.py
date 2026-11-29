# GEMM (LeetGPU #22) — Triton on the GB10 (sm_121).
# fp16 inputs, fp32 accumulate via tl.dot (fp16 inputs use tensor cores;
# out_dtype=fp32 accumulator), alpha/beta epilogue, fp16 store. The
# tolerance here is 0.05 — fp16 tensor-core precision is fine (unlike the
# fp32 matmul problem where tf32 failed 1e-4; fp16 inputs already carry
# 10-bit mantissas).
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, alpha, beta,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
    b_ptrs = b_ptr + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(k0 + rk[:, None] < N) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    c0 = tl.load(c_ptr + rm[:, None] * N + rn[None, :],
                 mask=(rm[:, None] < M) & (rn[None, :] < N), other=0.0).to(tl.float32)
    res = alpha * acc + beta * c0
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], res.to(tl.float16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          m: int, n: int, k: int, alpha: float, beta: float):
    BM, BN, BK = 128, 64, 64
    grid = ((m + BM - 1) // BM, (n + BN - 1) // BN)
    _gemm_kernel[grid](a, b, c, m, n, k, alpha, beta, BM=BM, BN=BN, BK=BK,
                       num_warps=4, num_stages=3)
