# INT8 quantized matmul (LeetGPU #32) — Triton on the GB10 (sm_121).
# C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC, -128, 127); rint = round-half-
# to-even (torch.round); the product sum accumulates int32-exact via
# tl.dot(int8, int8, acc int32) — tensor-core IMMA, exact.
# Zero-point correction applied algebraically in the epilogue (the CUDA
# winner's scheme): sum (a-zA)(b-zB) = S - zB*sa[i] - zA*sb[j] + K*zA*zB,
# with sa/sb the int32 row/col sums from two cheap pre-pass kernels.
import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tld


@triton.jit
def _rowsum_kernel(a_ptr, sa_ptr, k, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(0, K, BLOCK):
        m = (i + lanes) < K
        acc += tl.load(a_ptr + row * K + i + lanes, mask=m, other=0).to(tl.int32)
    tl.store(sa_ptr + row, tl.sum(acc))


@triton.jit
def _colsum_kernel(b_ptr, sb_ptr, n, K, N, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(0, K, BLOCK):
        m = (i + lanes) < K
        acc += tl.load(b_ptr + (i + lanes) * N + col, mask=m, other=0).to(tl.int32)
    tl.store(sb_ptr + col, tl.sum(acc))


@triton.jit
def _qmm_kernel(a_ptr, b_ptr, c_ptr, sa_ptr, sb_ptr,
                M, N, K, zA, zB, zC, scale,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                    mask=mmask[:, None] & kmask[None, :], other=0)
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :],
                    mask=kmask[:, None] & nmask[None, :], other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    sa = tl.load(sa_ptr + rm, mask=mmask, other=0)
    sb = tl.load(sb_ptr + rn, mask=nmask, other=0)
    corr = acc - zB * sa[:, None] - zA * sb[None, :] + zA * zB * K
    scaled = corr.to(tl.float32) * scale
    rr = tld.rint(scaled) + zC.to(tl.float32)
    res = tl.minimum(tl.maximum(rr, -128.0), 127.0)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], res.to(tl.int8),
             mask=mmask[:, None] & nmask[None, :])


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          scale_a: float, scale_b: float, scale_c: float,
          za: int, zb: int, zc: int, m: int, n: int, k: int):
    sa = torch.empty(m, device=a.device, dtype=torch.int32)
    sb = torch.empty(n, device=a.device, dtype=torch.int32)
    _rowsum_kernel[(m,)](a, sa, k, k, BLOCK=1024, num_warps=4)
    _colsum_kernel[(n,)](b, sb, n, k, n, BLOCK=1024, num_warps=4)
    BM, BN, BK = 64, 64, 64
    grid = ((m + BM - 1) // BM, (n + BN - 1) // BN)
    _qmm_kernel[grid](a, b, c, sa, sb, m, n, k, za, zb, zc,
                      scale_a * scale_b / scale_c,
                      BM=BM, BN=BN, BK=BK, num_warps=4)
