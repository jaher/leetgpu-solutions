# Softmax Attention Backward (LeetGPU #111) — Triton on the GB10
# (sm_121). Materialized-intermediate design: kernel A computes
# P = softmax(QK^T/sqrt(d)) rowwise to global (M×N fp32); kernel B
# computes dP = dO V^T (M×N); kernel C reduces D_i = rowsum(dP·P);
# kernel D writes dS = (dP − D)·P/scale; then three plain GEMM-tile
# kernels: dV = P^T dO, dQ = dS K, dK = dS^T Q. The online-softmax
# per-tile alternative normalizes P per N-tile (wrong — softmax rows
# span the full N) and needs cross-tile D; materializing costs M·N
# fp32 ×2 (512 KB at 256×256) and keeps every kernel a simple tile.
# fp32 ieee dots.
import torch
import triton
import triton.language as tl


@triton.jit
def _p_kernel(q_ptr, k_ptr, p_ptr, M, N, d, scale,
              BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < M
    mrow = tl.full((BM,), float("-inf"), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, 32):
            rk = k0 + tl.arange(0, 32)
            km = rk < d
            qv = tl.load(q_ptr + rm[:, None] * d + rk[None, :],
                         mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + rn[:, None] * d + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :] & mmask[:, None], sc, float("-inf"))
        mrow = tl.maximum(mrow, tl.max(sc, axis=1))
    zsum = tl.zeros((BM,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, 32):
            rk = k0 + tl.arange(0, 32)
            km = rk < d
            qv = tl.load(q_ptr + rm[:, None] * d + rk[None, :],
                         mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + rn[:, None] * d + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :] & mmask[:, None], sc, float("-inf"))
        p = tl.exp(sc - mrow[:, None])
        zsum += tl.sum(p, axis=1)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, 32):
            rk = k0 + tl.arange(0, 32)
            km = rk < d
            qv = tl.load(q_ptr + rm[:, None] * d + rk[None, :],
                         mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + rn[:, None] * d + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :] & mmask[:, None], sc, float("-inf"))
        p = tl.exp(sc - mrow[:, None]) / zsum[:, None]
        tl.store(p_ptr + rm[:, None] * N + rn[None, :], p,
                 mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _gemm_nt_kernel(a_ptr, b_ptr, c_ptr, M, N, Kd,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C = A @ B^T; A (M, Kd), B (N, Kd), C (M, N)
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, Kd, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < Kd
        av = tl.load(a_ptr + rm[:, None] * Kd + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        bv = tl.load(b_ptr + rn[:, None] * Kd + rk[None, :],
                     mask=nmask[:, None] & km[None, :], other=0.0)
        acc = tl.dot(av, tl.trans(bv), acc, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _rowsum_kernel(p_ptr, dp_ptr, D_ptr, M, N, BN: tl.constexpr):
    rm = tl.program_id(0)
    s = tl.zeros((), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nm = rn < N
        pv = tl.load(p_ptr + rm * N + rn, mask=nm, other=0.0)
        dv = tl.load(dp_ptr + rm * N + rn, mask=nm, other=0.0)
        s += tl.sum(pv * dv, axis=0)
    tl.store(D_ptr + rm, s)


@triton.jit
def _ds_kernel(p_ptr, dp_ptr, D_ptr, ds_ptr, N, scale, BN: tl.constexpr):
    rm = tl.program_id(0)
    D = tl.load(D_ptr + rm)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nm = rn < N
        pv = tl.load(p_ptr + rm * N + rn, mask=nm, other=0.0)
        dv = tl.load(dp_ptr + rm * N + rn, mask=nm, other=0.0)
        tl.store(ds_ptr + rm * N + rn, (dv - D) * pv * scale, mask=nm)


@triton.jit
def _gemm_nn_kernel(a_ptr, b_ptr, c_ptr, M, N, Kd,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C = A @ B; A (M, Kd), B (Kd, N), C (M, N)
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, Kd, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < Kd
        av = tl.load(a_ptr + rm[:, None] * Kd + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        bv = tl.load(b_ptr + rk[:, None] * N + rn[None, :],
                     mask=km[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _gemm_tn_kernel(a_ptr, b_ptr, c_ptr, M, N, Kd,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C = A^T @ B; A (M, Kd) -> A^T (Kd, M); B (M, N); C (Kd, N)
    pk = tl.program_id(0)
    pn = tl.program_id(1)
    rk = pk * BM + tl.arange(0, BM)     # rows of C = elements of Kd
    rn = pn * BN + tl.arange(0, BN)
    kmask = rk < Kd
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for m0 in range(0, M, BK):
        rm = m0 + tl.arange(0, BK)
        mm = rm < M
        av = tl.load(a_ptr + rm[None, :] * Kd + rk[:, None],
                     mask=mm[None, :] & kmask[:, None], other=0.0)
        bv = tl.load(b_ptr + rm[:, None] * N + rn[None, :],
                     mask=mm[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(c_ptr + rk[:, None] * N + rn[None, :], acc,
             mask=kmask[:, None] & nmask[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          dO: torch.Tensor, dQ: torch.Tensor, dK: torch.Tensor,
          dV: torch.Tensor, M: int, N: int, d: int):
    scale = 1.0 / (d ** 0.5)
    P = torch.empty(M, N, device="cuda", dtype=torch.float32)
    dP = torch.empty(M, N, device="cuda", dtype=torch.float32)
    dS = torch.empty(M, N, device="cuda", dtype=torch.float32)
    D = torch.empty(M, device="cuda", dtype=torch.float32)
    BM, BN, BK = 32, 32, 32
    _p_kernel[(M + 31) // 32,](Q, K, P, M, N, d, scale, BM=BM, BN=BN,
                               num_warps=4)
    _gemm_nt_kernel[((M + BM - 1) // BM, (N + BN - 1) // BN)](
        dO, V, dP, M, N, d, BM=BM, BN=BN, BK=BK, num_warps=4)
    _rowsum_kernel[(M,)](P, dP, D, M, N, BN=1024, num_warps=8)
    _ds_kernel[(M,)](P, dP, D, dS, N, scale, BN=1024, num_warps=8)
    _gemm_nn_kernel[((M + BM - 1) // BM, (d + BN - 1) // BN)](
        dS, K, dQ, M, d, N, BM=BM, BN=BN, BK=BK, num_warps=4)
    _gemm_tn_kernel[((N + BM - 1) // BM, (d + BN - 1) // BN)](
        P, dO, dV, M, d, N, BM=BM, BN=BN, BK=BK, num_warps=4)
    _gemm_tn_kernel[((N + BM - 1) // BM, (d + BN - 1) // BN)](
        dS, Q, dK, M, d, N, BM=BM, BN=BN, BK=BK, num_warps=4)
