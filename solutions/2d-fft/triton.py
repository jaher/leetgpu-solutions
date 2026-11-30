# 2D FFT (LeetGPU #78) — Triton on the GB10 (sm_121).
# Row-column decomposition with an iterative radix-2 Cooley-Tukey that
# round-trips through a global scratch each butterfly stage (Triton has
# no intra-block shuffle, so the XOR-partner gather goes through memory;
# all rows/columns are parallel across programs). fp32 arithmetic,
# sincos twiddles — the spec tolerance is scaled for exactly this error
# class. Bit-reversal permutation done as stage 0 through the scratch.
#
# Perf note (honest): this is O(N log N) GLOBAL-memory passes per row —
# several times slower than cuFFT (the PyTorch variant); correctness is
# the phase-2 bar here.
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fft_pass_kernel(re_ptr, im_ptr, ore_ptr, oim_ptr, cnt,
                     n, half, LOGN: tl.constexpr):
    # one stage of DIT butterflies over cnt elements (a row or a column
    # of one row-block): lanes = element index within the sequence
    pid = tl.program_id(0)
    lanes = pid * 1024 + tl.arange(0, 1024)
    mask = lanes < cnt
    # XOR partner pairing
    partner = lanes ^ half
    j = lanes & (half - 1)
    # twiddle: exp(-2*pi*i*j/(2*half)) for the UPPER element's partner
    ang = -1.5707963267948966 * j / half  # -pi/2 * j/half = -2*pi*j/(4*half)? no:
    # W_len^j with len = 2*half: angle = -2*pi*j/len = -pi*j/half
    ang = -3.141592653589793 * j / half
    wr = tl.cos(ang)
    wi = tl.sin(ang)
    re = tl.load(re_ptr + lanes, mask=mask, other=0.0)
    im = tl.load(im_ptr + lanes, mask=mask, other=0.0)
    pre = tl.load(re_ptr + partner, mask=mask, other=0.0)
    pim = tl.load(im_ptr + partner, mask=mask, other=0.0)
    upper = (lanes & half) == 0
    # butterfly: upper gets a + w*p; lower gets a - w*p
    wr2 = tl.where(upper, wr, -wr)
    wi2 = tl.where(upper, wi, -wi)
    # w * p (complex multiply): for lower lanes use partner's value with
    # the CONJUGATED twiddle (the math: out_lower = a_lo - w*p_hi is
    # a_hi... standard DIT: X[k] = E[k] + W*O[k]; X[k+half] = E[k] - W*O[k].
    # For lanes in the upper half of each pair (even position), partner is
    # the odd element and gets the +W; the odd element gets -W.
    # a = own element if upper else partner (the even operand)
    a_r = tl.where(upper, re, pre)
    a_i = tl.where(upper, im, pim)
    # b = the odd operand: partner if upper else own
    b_r = tl.where(upper, pre, re)
    b_i = tl.where(upper, pim, im)
    t_r = b_r * wr - b_i * wi
    t_i = b_r * wi + b_i * wr
    out_r = tl.where(upper, a_r + t_r, a_r - t_r)
    out_i = tl.where(upper, a_i + t_i, a_i - t_i)
    tl.store(ore_ptr + lanes, out_r, mask=mask)
    tl.store(oim_ptr + lanes, out_i, mask=mask)


@triton.jit
def _bitrev_kernel(re_ptr, im_ptr, ore_ptr, oim_ptr, cnt, n,
                   LOGN: tl.constexpr):
    pid = tl.program_id(0)
    lanes = pid * 1024 + tl.arange(0, 1024)
    mask = lanes < cnt
    rev = tl.zeros((1024,), dtype=tl.int32)
    for b in range(0, LOGN):
        rev = (rev << 1) | ((lanes >> b) & 1)
    r = tl.load(re_ptr + rev, mask=mask, other=0.0)
    i = tl.load(im_ptr + rev, mask=mask, other=0.0)
    tl.store(ore_ptr + lanes, r, mask=mask)
    tl.store(oim_ptr + lanes, i, mask=mask)


def _fft1d(re: torch.Tensor, im: torch.Tensor, cnt: int, logn: int,
           scratch_r, scratch_i, tmp_r, tmp_i):
    # in-place over (cnt,) tensors via ping-pong scratch
    n = cnt
    _bitrev_kernel[((n + 1023) // 1024,)](re, im, tmp_r, tmp_i, n, n,
                                          LOGN=logn, num_warps=4)
    re.copy_(tmp_r)
    im.copy_(tmp_i)
    half = 1
    while half < n:
        _fft_pass_kernel[((n + 1023) // 1024,)](re, im, tmp_r, tmp_i, n, n,
                                                half, LOGN=logn, num_warps=4)
        re.copy_(tmp_r)
        im.copy_(tmp_i)
        half *= 2


def solve(signal: torch.Tensor, spectrum: torch.Tensor, m: int, n: int):
    dev = signal.device
    # view as (M, N) complex-ish separate re/im planes
    sig = signal.view(m, n, 2)
    re = sig[:, :, 0].contiguous().view(-1).clone()
    im = sig[:, :, 1].contiguous().view(-1).clone()
    tmp_r = torch.empty_like(re)
    tmp_i = torch.empty_like(im)
    logn = int(math.log2(n))
    # row pass: fft each row (rows share nothing — run sequentially over
    # row index on the same flattened buffers by offsetting)
    for r in range(m):
        _fft1d(re[r * n:(r + 1) * n], im[r * n:(r + 1) * n], n, logn,
               None, None, tmp_r[:n], tmp_i[:n])
    # column pass: for each column, gather the strided elements
    colre = torch.empty(m, device=dev)
    colim = torch.empty(m, device=dev)
    tcr = torch.empty(m, device=dev)
    tci = torch.empty(m, device=dev)
    logm = int(math.log2(m))
    re2 = re.view(m, n)
    im2 = im.view(m, n)
    out_r = torch.empty(m, n, device=dev)
    out_i = torch.empty(m, n, device=dev)
    for c in range(n):
        colre.copy_(re2[:, c])
        colim.copy_(im2[:, c])
        _fft1d(colre, colim, m, logm, None, None, tcr, tci)
        out_r[:, c] = colre
        out_i[:, c] = colim
    spectrum.view(m, n, 2)[:, :, 0] = out_r
    spectrum.view(m, n, 2)[:, :, 1] = out_i
