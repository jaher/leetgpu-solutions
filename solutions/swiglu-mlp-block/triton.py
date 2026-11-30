# SwiGLU MLP block (LeetGPU #84) — Triton on the GB10 (sm_121).
# Stage 1: fused dual-GEMM — one program per (m-tile, f-tile) computes
# gate and up tiles in one K loop (x tile loaded once per K chunk),
# applies SiLU(gate)*up in registers, stores h (M,F). Stage 2: plain
# GEMM h @ W_down -> output. fp32 ieee dot (tf32 default would fail
# the 2e-3 bar on the K<=512 cases).
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_stage1(x_ptr, wg_ptr, wu_ptr, h_ptr, M, D, F,
                   BM: tl.constexpr, BF: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pf = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rf = pf * BF + tl.arange(0, BF)
    mmask = rm < M
    fmask = rf < F
    acc_g = tl.zeros((BM, BF), dtype=tl.float32)
    acc_u = tl.zeros((BM, BF), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < D
        xv = tl.load(x_ptr + rm[:, None] * D + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        wg = tl.load(wg_ptr + rk[:, None] * F + rf[None, :],
                     mask=km[:, None] & fmask[None, :], other=0.0)
        wu = tl.load(wu_ptr + rk[:, None] * F + rf[None, :],
                     mask=km[:, None] & fmask[None, :], other=0.0)
        acc_g = tl.dot(xv, wg, acc_g, input_precision="ieee")
        acc_u = tl.dot(xv, wu, acc_u, input_precision="ieee")
    silu = acc_g / (1.0 + tl.exp(-acc_g))
    h = silu * acc_u
    tl.store(h_ptr + rm[:, None] * F + rf[None, :], h,
             mask=mmask[:, None] & fmask[None, :])


@triton.jit
def _gemm_kernel(h_ptr, wd_ptr, o_ptr, M, F, D,
                 BM: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pd = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rd = pd * BD + tl.arange(0, BD)
    mmask = rm < M
    dmask = rd < D
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for k0 in range(0, F, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < F
        hv = tl.load(h_ptr + rm[:, None] * F + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        wd = tl.load(wd_ptr + rk[:, None] * D + rd[None, :],
                     mask=km[:, None] & dmask[None, :], other=0.0)
        acc = tl.dot(hv, wd, acc, input_precision="ieee")
    tl.store(o_ptr + rm[:, None] * D + rd[None, :], acc,
             mask=mmask[:, None] & dmask[None, :])


def solve(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
          w_down: torch.Tensor, output: torch.Tensor, M: int, d_model: int,
          d_ffn: int):
    h = torch.empty(M, d_ffn, device=x.device, dtype=torch.float32)
    BM, BF, BK = 16, 32, 64
    _swiglu_stage1[((M + BM - 1) // BM, (d_ffn + BF - 1) // BF)](
        x, w_gate, w_up, h, M, d_model, d_ffn, BM=BM, BF=BF, BK=BK,
        num_warps=4)
    BM2, BD2, BK2 = 16, 32, 64
    _gemm_kernel[((M + BM2 - 1) // BM2, (d_model + BD2 - 1) // BD2)](
        h, w_down, output, M, d_ffn, d_model, BM=BM2, BD=BD2, BK=BK2,
        num_warps=4)
