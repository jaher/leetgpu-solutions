# LoRA Linear (LeetGPU #85) — Triton on the GB10 (sm_121).
# out = x @ W^T + s * (x @ A^T) @ B^T. Two kernels:
#  1. hidden = x @ A^T ((batch, rank) — the LOW-RANK GEMM, cheap:
#     rank <= 256), computed with fp32 ieee dot.
#  2. fused base+scale*lora GEMM: one program per (batch-tile, dout-tile)
#     streams K over d_in for the base term, then adds s * (hidden-tile
#     @ B^T) (rank-length inner loop, no K split needed since rank is
#     small) in registers.
# W/A/B are (out, in) row-major — loads use transposed index math.
import torch
import triton
import triton.language as tl


@triton.jit
def _lora_hidden_kernel(x_ptr, a_ptr, h_ptr, batch, din, rank,
                        BM: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
    pb = tl.program_id(0)
    pr = tl.program_id(1)
    rm = pb * BM + tl.arange(0, BM)
    rr = pr * BR + tl.arange(0, BR)
    mmask = rm < batch
    rmask = rr < rank
    acc = tl.zeros((BM, BR), dtype=tl.float32)
    for k0 in range(0, din, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < din
        xv = tl.load(x_ptr + rm[:, None] * din + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        # A (rank, din): A^T[k, r] = A[r, k]
        av = tl.load(a_ptr + rr[:, None] * din + rk[None, :],
                     mask=rmask[:, None] & km[None, :], other=0.0)
        acc = tl.dot(xv, tl.trans(av), acc, input_precision="ieee")
    tl.store(h_ptr + rm[:, None] * rank + rr[None, :], acc,
             mask=mmask[:, None] & rmask[None, :])


@triton.jit
def _lora_out_kernel(x_ptr, w_ptr, b_ptr, h_ptr, o_ptr, batch, din, dout,
                     rank, scale,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pb = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pb * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < batch
    nmask = rn < dout
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, din, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < din
        xv = tl.load(x_ptr + rm[:, None] * din + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        wv = tl.load(w_ptr + rn[:, None] * din + rk[None, :],
                     mask=nmask[:, None] & km[None, :], other=0.0)
        acc = tl.dot(xv, tl.trans(wv), acc, input_precision="ieee")
    # lora term: s * (h @ B^T) — rank-length loop (rank <= 256)
    lacc = tl.zeros((BM, BN), dtype=tl.float32)
    for r0 in range(0, rank, BK):
        rr = r0 + tl.arange(0, BK)
        rmk = rr < rank
        hv = tl.load(h_ptr + rm[:, None] * rank + rr[None, :],
                     mask=mmask[:, None] & rmk[None, :], other=0.0)
        bv = tl.load(b_ptr + rn[:, None] * rank + rr[None, :],
                     mask=nmask[:, None] & rmk[None, :], other=0.0)
        lacc = tl.dot(hv, tl.trans(bv), lacc, input_precision="ieee")
    tl.store(o_ptr + rm[:, None] * dout + rn[None, :],
             acc + scale * lacc, mask=mmask[:, None] & nmask[None, :])


def solve(x: torch.Tensor, w: torch.Tensor, a: torch.Tensor,
          b: torch.Tensor, output: torch.Tensor, batch: int, d_in: int,
          d_out: int, rank: int, lora_scale: float):
    h = torch.empty(batch, rank, device=x.device, dtype=torch.float32)
    BM, BR, BK = 16, 16, 64
    _lora_hidden_kernel[((batch + BM - 1) // BM, (rank + BR - 1) // BR)](
        x, a, h, batch, d_in, rank, BM=BM, BR=BR, BK=BK, num_warps=4)
    BM2, BN2, BK2 = 16, 32, 64
    _lora_out_kernel[((batch + BM2 - 1) // BM2, (d_out + BN2 - 1) // BN2)](
        x, w, b, h, output, batch, d_in, d_out, rank, lora_scale,
        BM=BM2, BN=BN2, BK=BK2, num_warps=4)
