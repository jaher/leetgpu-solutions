# Sorting (LeetGPU #15, hard) — Triton on the GB10 (sm_121).
# LSD radix sort, four 8-bit digit passes over sign-magnitude uint32
# keys (fp32 -> sortable uint32: negatives ~bits, positives bits|2^31;
# exact IEEE total order: -0.0 sorts before +0.0). Each pass is ONE
# program (grid (1,)): stream N keys in CH-chunks, build the 256-bin
# histogram via a (CH,256) onehot matmul-free column sum, exclusive-
# scan it into base, then re-stream scattering each key to
# pos = base[digit] + same-digit-before-me, with the running counter
# `cnt` carried across chunks — single program => index order within
# the digit = stability, which is REQUIRED per pass (the #36 lesson:
# atomic tickets give arrival order and corrupt lower-byte order).
#
# Two Triton traps hit here:
# 1. `tl.sum(precnt, axis=1)` sums ALL digit columns — for each lane
#    that counts every earlier lane's digit, i.e. lane index, not
#    same-digit count. Selecting the OWN digit column needs an
#    elementwise multiply by the (digit==my-digit) mask, not a sum
#    over axis=1, and a 2-D tl.gather with a (CH,1) index blows the
#    101 KB shared-memory limit (broadcast materializes CH*256 fp64).
# 2. Scalar 2^31/2^32-1 literals in int32 context overflow ("Scalar
#    2147483648 is out of range for type int32") — split keys into
#    high bit + low-31-bits and use 2147483647-max arithmetic.
# Masked lanes (other=0 => digit 0) are zeroed in the onehot BEFORE
# both the histogram and the scatter accounting.
import torch
import triton
import triton.language as tl


@triton.jit
def _f2u_kernel(x_ptr, u_ptr, N):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < N
    x = tl.load(x_ptr + i, mask=m, other=0.0)
    b = x.to(tl.int32, bitcast=True).to(tl.uint32)
    bh = (b >> 31).to(tl.uint32)          # sign bit
    bl = b & 2147483647                   # low 31 bits
    # negative: key = ~b = 0x7FFFFFFF - bl ; non-negative: bl + 2^31
    u = tl.where(bh == 1, 2147483647 - bl, bl + 2147483648)
    tl.store(u_ptr + i, u, mask=m)


@triton.jit
def _u2f_kernel(u_ptr, x_ptr, N):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < N
    u = tl.load(u_ptr + i, mask=m, other=0)
    # u arrives as int32: (u >> 31) is an ARITHMETIC shift — negative
    # keys give -1, not 1. Test the sign with != 0, not == 1.
    uh = (u >> 31).to(tl.int32)           # 0 or -1
    ul = u & 2147483647                   # low 31 bits
    # key >= 2^31: bits = key - 2^31 = ul ; else bits = ~key = -1 - ul
    b = tl.where(uh != 0, ul, -1 - ul)
    x = b.to(tl.float32, bitcast=True)
    tl.store(x_ptr + i, x, mask=m)


@triton.jit
def _radix_pass_kernel(u_ptr, o_ptr, N, shift, CH: tl.constexpr):
    DR: tl.constexpr = 256
    # pass 1: histogram
    hist = tl.zeros((DR,), dtype=tl.float64)
    for c0 in range(0, N, CH):
        ii = c0 + tl.arange(0, CH)
        mm = ii < N
        kk = tl.load(u_ptr + ii, mask=mm, other=0)
        dd = (kk >> shift) & 255
        onehot = (dd[:, None] == tl.arange(0, DR)[None, :]).to(tl.float64)
        onehot = tl.where(mm[:, None], onehot, 0.0)
        hist += tl.sum(onehot, axis=0)
    base = tl.cumsum(hist, axis=0) - hist     # exclusive per-digit base
    # pass 2: stable scatter in index order
    cnt = base
    for c0 in range(0, N, CH):
        ii = c0 + tl.arange(0, CH)
        mm = ii < N
        kk = tl.load(u_ptr + ii, mask=mm, other=0)
        dd = (kk >> shift) & 255
        pos0 = tl.gather(cnt, dd, 0)          # running base[digit]
        onehot = (dd[:, None] == tl.arange(0, DR)[None, :]).to(tl.float64)
        onehot = tl.where(mm[:, None], onehot, 0.0)
        precnt = tl.cumsum(onehot, axis=0) - onehot
        # own-digit column only (multiply by digit==my-digit mask)
        own = (tl.arange(0, DR)[None, :] == dd[:, None]).to(tl.float64)
        pre_d = tl.sum(precnt * own, axis=1)
        pos = (pos0 + pre_d).to(tl.int64)
        tl.store(o_ptr + pos, kk, mask=mm)
        cnt = cnt + tl.sum(onehot, axis=0)    # advance running counter


def solve(data: torch.Tensor, n: int):
    N = n
    u = torch.empty(N, device="cuda", dtype=torch.int32)
    t = torch.empty(N, device="cuda", dtype=torch.int32)
    _f2u_kernel[(N + 1023) // 1024,](data, u, N)
    src, dst = u, t
    for shift in (0, 8, 16, 24):
        _radix_pass_kernel[(1,)](src, dst, N, shift, CH=1024,
                                 num_warps=8)
        src, dst = dst, src
    _u2f_kernel[(N + 1023) // 1024,](src, data, N)
