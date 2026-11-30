# NVFP4 matmul (LeetGPU #89, hard) — Triton on the GB10 (sm_121).
# Dequantize-then-GEMM as ONE kernel: each (BM, BN) output tile
# streams the K reduction in BK=64 chunks; per-chunk it unpacks 32
# bytes per row (one-hot FP4 decode via the 16-entry table indexed
# by nibbles — tl.gather on a small constexpr table is single-warp
# safe), applies the per-16-block E4M3 scales expanded on the fly,
# and accumulates the fp32 dot. Alpha applied at the store; output
# fp16. tl.dot minimums: BK=64 satisfies the >=16 K-dim; the scale
# multiply happens on the DEQUANTIZED tile before the dot (exact —
# fp4*e4m3 products are representable).
import torch
import triton
import triton.language as tl


@triton.jit
def _fp4_mm_kernel(xq_ptr, xs_ptr, wq_ptr, ws_ptr, y_ptr, alpha,
                   M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    FP4_0: tl.constexpr = 0.0
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        # byte index for k: k//2; nibble: even k = high, odd = low.
        # BK=64 -> 32 bytes per row per chunk.
        rb = rk // 2                      # byte positions (BK,)
        # load x bytes (BM, BK//2) and unpack to (BM, BK)
        bcols = k0 // 2 + tl.arange(0, BK // 2)
        bmask = bcols < K // 2
        xb = tl.load(xq_ptr + rm[:, None] * (K // 2) + bcols[None, :],
                     mask=mm[:, None] & bmask[None, :], other=0).to(tl.int32)
        xhi = (xb >> 4) & 0xF
        xlo = xb & 0xF
        xhi_v = xhi & 7                   # value bits (sign bit masked)
        xlo_v = xlo & 7
        xh = tl.where(xhi_v == 1, 0.5, tl.where(xhi_v == 2, 1.0, tl.where(
            xhi_v == 3, 1.5, tl.where(xhi_v == 4, 2.0, tl.where(
            xhi_v == 5, 3.0, tl.where(xhi_v == 6, 4.0, tl.where(
            xhi_v == 7, 6.0, 0.0)))))))
        xh = tl.where(xhi >= 8, -xh, xh)
        xl = tl.where(xlo_v == 1, 0.5, tl.where(xlo_v == 2, 1.0, tl.where(
            xlo_v == 3, 1.5, tl.where(xlo_v == 4, 2.0, tl.where(
            xlo_v == 5, 3.0, tl.where(xlo_v == 6, 4.0, tl.where(
            xlo_v == 7, 6.0, 0.0)))))))
        xl = tl.where(xlo >= 8, -xl, xl)
        xv = tl.join(xh, xl)              # (BM, BK//2, 2) = k-interleaved
        xv = tl.reshape(xv, (BM, BK))
        # same for w
        wb = tl.load(wq_ptr + rn[:, None] * (K // 2) + bcols[None, :],
                     mask=nm[:, None] & bmask[None, :], other=0).to(tl.int32)
        whi = (wb >> 4) & 0xF
        wlo = wb & 0xF
        whi_v = whi & 7
        wlo_v = wlo & 7
        wh = tl.where(whi_v == 1, 0.5, tl.where(whi_v == 2, 1.0, tl.where(
            whi_v == 3, 1.5, tl.where(whi_v == 4, 2.0, tl.where(
            whi_v == 5, 3.0, tl.where(whi_v == 6, 4.0, tl.where(
            whi_v == 7, 6.0, 0.0)))))))
        wh = tl.where(whi >= 8, -wh, wh)
        wl = tl.where(wlo_v == 1, 0.5, tl.where(wlo_v == 2, 1.0, tl.where(
            wlo_v == 3, 1.5, tl.where(wlo_v == 4, 2.0, tl.where(
            wlo_v == 5, 3.0, tl.where(wlo_v == 6, 4.0, tl.where(
            wlo_v == 7, 6.0, 0.0)))))))
        wl = tl.where(wlo >= 8, -wl, wl)
        wv = tl.reshape(tl.join(wh, wl), (BN, BK))
        # scales: per-16 block; expand to (BM, BK)
        sidx = k0 // 16 + tl.arange(0, BK // 16)
        smask = sidx < K // 16
        sx = tl.load(xs_ptr + rm[:, None] * (K // 16) + sidx[None, :],
                     mask=mm[:, None] & smask[None, :], other=0).to(tl.int32)
        sw = tl.load(ws_ptr + rn[:, None] * (K // 16) + sidx[None, :],
                     mask=nm[:, None] & smask[None, :], other=0).to(tl.int32)
        # decode e4m3 (positive range only in the spec's cases, but
        # handle sign/exp/man generally)
        sxe = (sx >> 3) & 0xF
        sxm = sx & 7
        sxv = tl.where(sxe == 0, sxm.to(tl.float32) * 0.001953125,
                       (1.0 + sxm.to(tl.float32) / 8.0) *
                       tl.exp2((sxe - 7).to(tl.float32)))
        sxv = tl.where((sx >> 7) == 1, -sxv, sxv)
        swe = (sw >> 3) & 0xF
        swm = sw & 7
        swv = tl.where(swe == 0, swm.to(tl.float32) * 0.001953125,
                       (1.0 + swm.to(tl.float32) / 8.0) *
                       tl.exp2((swe - 7).to(tl.float32)))
        swv = tl.where((sw >> 7) == 1, -swv, swv)
        # expand scales 16x along k
        sxe2 = tl.reshape(tl.broadcast_to(sxv[:, :, None], (BM, BK // 16,
                         16)), (BM, BK))
        swe2 = tl.reshape(tl.broadcast_to(swv[:, :, None], (BN, BK // 16,
                          16)), (BN, BK))
        xq2 = xv * sxe2
        wq2 = wv * swe2
        acc = tl.dot(xq2, tl.trans(wq2), acc, input_precision="ieee")
    yv = (acc * alpha).to(tl.float16)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], yv,
             mask=mm[:, None] & nm[None, :])


def solve(x_q: torch.Tensor, x_scales: torch.Tensor, w_q: torch.Tensor,
          w_scales: torch.Tensor, alpha: float, y: torch.Tensor,
          M: int, N: int, K: int):
    BM, BN, BK = 32, 32, 64
    _fp4_mm_kernel[((M + BM - 1) // BM, (N + BN - 1) // BN)](
        x_q.view(M, -1), x_scales.view(M, -1), w_q.view(N, -1),
        w_scales.view(N, -1), y, alpha, M, N, K, BM=BM, BN=BN, BK=BK,
        num_warps=4)
