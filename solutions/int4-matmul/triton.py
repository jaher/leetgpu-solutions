# INT4 Weight-Only Quantized MatMul (LeetGPU #81) — Triton on the GB10
# (sm_121). Each program tiles (BM x BN) of y = x @ W^T: streams K in
# BK chunks, unpacking int4 nibbles on the fly (HIGH = even k, LOW =
# odd k), dequantizing with the group scale (k // group_size), fp32
# ieee dot (tf32 default fails the tolerance), fp16 store.
import torch
import triton
import triton.language as tl


@triton.jit
def _int4_gemm(x_ptr, wq_ptr, s_ptr, y_ptr, M, N, K, G,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        xv = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                     mask=mmask[:, None] & kmask[None, :], other=0.0)
        # unpack: byte j holds even-k nibble (high) and odd-k nibble (low)
        rb = (k0 // 2) + tl.arange(0, BK // 2)
        bmask = rb < K // 2
        wq = tl.load(wq_ptr + rn[:, None] * (K // 2) + rb[None, :],
                     mask=nmask[:, None] & bmask[None, :], other=0)
        hi = ((wq >> 4) & 0xF).to(tl.float32) - 8.0
        lo = (wq & 0xF).to(tl.float32) - 8.0
        # interleave back to k order: (BN, BK/2, 2) -> (BN, BK)
        w4 = tl.join(hi, lo)                    # (BN, BK/2, 2)
        w4 = tl.reshape(w4, (BN, BK))
        # group scale per k index
        grp = (k0 + tl.arange(0, BK)) // G
        gsc = tl.load(s_ptr + rn[:, None] * ((K + G - 1) // G) + grp[None, :],
                      mask=nmask[:, None] & kmask[None, :], other=0.0)
        wt = (w4 * gsc).to(tl.float16)
        acc = tl.dot(xv, tl.trans(wt), acc, input_precision="ieee")
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16),
             mask=mmask[:, None] & nmask[None, :])


def solve(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor,
          y: torch.Tensor, M: int, N: int, K: int, group_size: int):
    BM, BN, BK = 32, 32, 64
    grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
    _int4_gemm[grid](x, w_q, scales, y, M, N, K, group_size,
                     BM=BM, BN=BN, BK=BK, num_warps=4)
