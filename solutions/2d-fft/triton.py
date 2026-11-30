# 2D FFT (LeetGPU #78) — Triton restructure: batched row passes over ALL rows at once
# (2-D grid: row-block x lanes), then one smem-free transpose kernel, the same batched
# pass over the transposed planes, transpose back. ~26 launches total (was ~49k).
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _bitrev_rows_kernel(re_ptr, im_ptr, ore_ptr, oim_ptr, n, ROWS,
                        LOGN: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.program_id(1)
    lanes = pid * BLK + tl.arange(0, BLK)
    mask = lanes < n
    rev = tl.zeros((BLK,), dtype=tl.int32)
    for b in range(0, LOGN):
        rev = (rev << 1) | ((lanes >> b) & 1)
    base = r * n
    rv = tl.load(re_ptr + base + rev, mask=mask, other=0.0)
    iv = tl.load(im_ptr + base + rev, mask=mask, other=0.0)
    tl.store(ore_ptr + base + lanes, rv, mask=mask)
    tl.store(oim_ptr + base + lanes, iv, mask=mask)


@triton.jit
def _fft_stage_rows_kernel(re_ptr, im_ptr, ore_ptr, oim_ptr, n, half,
                           ROWS, BLK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.program_id(1)
    lanes = pid * BLK + tl.arange(0, BLK)
    mask = lanes < n
    partner = lanes ^ half
    j = lanes & (half - 1)
    ang = -3.141592653589793 * j / half
    wr = tl.cos(ang)
    wi = tl.sin(ang)
    base = r * n
    re = tl.load(re_ptr + base + lanes, mask=mask, other=0.0)
    im = tl.load(im_ptr + base + lanes, mask=mask, other=0.0)
    pre = tl.load(re_ptr + base + partner, mask=mask, other=0.0)
    pim = tl.load(im_ptr + base + partner, mask=mask, other=0.0)
    upper = (lanes & half) == 0
    a_r = tl.where(upper, re, pre)
    a_i = tl.where(upper, im, pim)
    b_r = tl.where(upper, pre, re)
    b_i = tl.where(upper, pim, im)
    t_r = b_r * wr - b_i * wi
    t_i = b_r * wi + b_i * wr
    out_r = tl.where(upper, a_r + t_r, a_r - t_r)
    out_i = tl.where(upper, a_i + t_i, a_i - t_i)
    tl.store(ore_ptr + base + lanes, out_r, mask=mask)
    tl.store(oim_ptr + base + lanes, out_i, mask=mask)


@triton.jit
def _transpose2d_kernel(re_ptr, im_ptr, ore_ptr, oim_ptr, M, N,
                        BT: tl.constexpr):
    # out[j, i] = in[i, j] for (M, N) row-major planes, 32x32 tiles
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BT + tl.arange(0, BT)
    j = pj * BT + tl.arange(0, BT)
    im_ = i[:, None] < M
    jm = j[None, :] < N
    msk = im_ & jm
    src_r = i[:, None] * N + j[None, :]
    rv = tl.load(re_ptr + src_r, mask=msk, other=0.0)
    iv = tl.load(im_ptr + src_r, mask=msk, other=0.0)
    dst_r = j[:, None] * M + i[None, :]
    tl.store(ore_ptr + dst_r, tl.trans(rv), mask=(j[:, None] < N) & (i[None, :] < M))
    tl.store(oim_ptr + dst_r, tl.trans(iv), mask=(j[:, None] < N) & (i[None, :] < M))


def _fft_batched(re, im, cnt, logn, tmp_r, tmp_i):
    rows = re.shape[0]
    grid1 = ((cnt + 1023) // 1024, rows)
    _bitrev_rows_kernel[grid1](re, im, tmp_r, tmp_i, cnt, rows,
                               LOGN=logn, BLK=1024, num_warps=4)
    re, tmp_r = tmp_r, re
    im, tmp_i = tmp_i, im
    half = 1
    while half < cnt:
        _fft_stage_rows_kernel[grid1](re, im, tmp_r, tmp_i, cnt, half, rows,
                                      BLK=1024, num_warps=4)
        re, tmp_r = tmp_r, re
        im, tmp_i = tmp_i, im
        half *= 2
    return re, im


def solve(signal: torch.Tensor, spectrum: torch.Tensor, m: int, n: int):
    dev = signal.device
    sig = signal.view(m, n, 2)
    re = sig[:, :, 0].contiguous().clone()
    im = sig[:, :, 1].contiguous().clone()
    tmp_r = torch.empty_like(re)
    tmp_i = torch.empty_like(im)
    logn = int(math.log2(n))
    re, im = _fft_batched(re, im, n, logn, tmp_r, tmp_i)
    # transpose (m, n) -> (n, m)
    tre = torch.empty(n, m, device=dev)
    tim = torch.empty(n, m, device=dev)
    ore = torch.empty(n, m, device=dev)
    oim = torch.empty(n, m, device=dev)
    BT = 32
    grid = ((m + BT - 1) // BT, (n + BT - 1) // BT)
    _transpose2d_kernel[grid](re, im, tre, tim, m, n, BT=BT)
    # re/im now alias tre/tim? no — copy for ping-pong bases
    re2 = tre.contiguous()
    im2 = tim.contiguous()
    logm = int(math.log2(m))
    re2, im2 = _fft_batched(re2, im2, m, logm, ore, oim)
    # re2/im2 are (n, m): column-FFT results of the original; transpose back
    outr = torch.empty(n, m, device=dev)
    outi = torch.empty(n, m, device=dev)
    grid2 = ((n + BT - 1) // BT, (m + BT - 1) // BT)
    _transpose2d_kernel[grid2](re2, im2, outr, outi, n, m, BT=BT)
    sp = spectrum.view(n, m, 2)
    sp[:, :, 0] = outr
    sp[:, :, 1] = outi
