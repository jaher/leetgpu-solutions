# Fast Fourier Transform (LeetGPU #39, hard) — Triton on the GB10
# (sm_121). Iterative Cooley-Tukey DIT, all stages over global
# memory: (1) bit-reversal permutation into scratch; (2) log2(N)
# butterfly stages, one launch per span, one program per 1024
# butterfly PAIRS (pair p with p+span inside a 2*span window —
# consecutive threads cover consecutive m within a window, so
# global loads/stores coalesce). Twiddles exp(-j*pi*m/span) in fp64
# (libdevice cos/sin on double), butterflies in fp32 — 1e-3
# tolerance is generous. The in-register reshape-view variant of the
# smem stages loses the (rows, 2span) element layout through
# tl.join (which appends an axis instead of concatenating), so the
# global-stage path is used for ALL spans — same asymptotics.
import torch
import triton
import triton.language as tl


@triton.jit
def _bitrev_kernel(sre_ptr, sim_ptr, dre_ptr, dim_ptr, n, bits):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < n
    r = tl.zeros((1024,), dtype=tl.int32)
    ib = i.to(tl.int32)
    for b in range(bits):
        r |= ((ib >> b) & 1) << (bits - 1 - b)
    re = tl.load(sre_ptr + i, mask=m, other=0.0)
    im = tl.load(sim_ptr + i, mask=m, other=0.0)
    tl.store(dre_ptr + r, re, mask=m)
    tl.store(dim_ptr + r, im, mask=m)


@triton.jit
def _stage_kernel(re_ptr, im_ptr, n, span, half):
    # one program per 1024 butterfly pairs; pair index i in [0, half)
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < half
    window = 2 * span
    win = i // span
    mm = (i - win * span).to(tl.float64)      # 0..span-1
    p = win * window + mm.to(tl.int32)
    q = p + span
    ang = -3.141592653589793 * mm / span
    wr = tl.cos(ang).to(tl.float32)
    wi = tl.sin(ang).to(tl.float32)
    vr = tl.load(re_ptr + q, mask=m, other=0.0)
    vi = tl.load(im_ptr + q, mask=m, other=0.0)
    ur = tl.load(re_ptr + p, mask=m, other=0.0)
    ui = tl.load(im_ptr + p, mask=m, other=0.0)
    tr = vr * wr - vi * wi
    ti = vr * wi + vi * wr
    tl.store(re_ptr + p, ur + tr, mask=m)
    tl.store(im_ptr + p, ui + ti, mask=m)
    tl.store(re_ptr + q, ur - tr, mask=m)
    tl.store(im_ptr + q, ui - ti, mask=m)


def solve(signal: torch.Tensor, spectrum: torch.Tensor, n: int):
    bits = 0
    while (1 << bits) < n:
        bits += 1
    re = signal[0::2].contiguous()
    im = signal[1::2].contiguous()
    rev_re = torch.empty_like(re)
    rev_im = torch.empty_like(im)
    _bitrev_kernel[(n + 1023) // 1024,](re, im, rev_re, rev_im, n, bits)
    span = 1
    half = n // 2
    while span < n:
        _stage_kernel[((half + 1023) // 1024,)](rev_re, rev_im, n, span,
                                                half, num_warps=4)
        span <<= 1
    spectrum[0::2] = rev_re
    spectrum[1::2] = rev_im
