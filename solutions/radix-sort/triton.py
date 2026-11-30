# Radix sort (LeetGPU #36, hard) — Triton on the GB10 (sm_121).
# Four 8-bit LSD passes over bare uint32 keys, each pass ONE program
# (the sorting #15 design, integer keys): stream N keys in CH-chunks,
# build the 256-bin histogram via a (CH,256) one-hot column sum,
# exclusive-scan it into bases, then re-stream scattering each key to
# base[digit] + same-digit-before-me with the running counter carried
# across chunks — single program = index-order stability per pass,
# which LSD radix REQUIRES (the #36 CUDA lesson: atomic tickets give
# arrival order and corrupt lower-byte order even for bare keys).
# int64 histogram lanes (counts < 2^53 exact); keys stay int32-viewed
# uint32 (bit-exact pass-through — no arithmetic on keys beyond
# shifts/masks).
import torch
import triton
import triton.language as tl


@triton.jit
def _radix_pass_kernel(src_ptr, dst_ptr, N, shift, CH: tl.constexpr):
    DR: tl.constexpr = 256
    # pass 1: histogram
    hist = tl.zeros((DR,), dtype=tl.float64)
    for c0 in range(0, N, CH):
        ii = c0 + tl.arange(0, CH)
        mm = ii < N
        kk = tl.load(src_ptr + ii, mask=mm, other=0)
        dd = (kk >> shift) & 255
        onehot = (dd[:, None] == tl.arange(0, DR)[None, :]).to(tl.float64)
        onehot = tl.where(mm[:, None], onehot, 0.0)
        hist += tl.sum(onehot, axis=0)
    base = tl.cumsum(hist, axis=0) - hist       # exclusive per-digit
    # pass 2: stable scatter in index order
    cnt = base
    for c0 in range(0, N, CH):
        ii = c0 + tl.arange(0, CH)
        mm = ii < N
        kk = tl.load(src_ptr + ii, mask=mm, other=0)
        dd = (kk >> shift) & 255
        pos0 = tl.gather(cnt, dd, 0)            # running base[digit]
        onehot = (dd[:, None] == tl.arange(0, DR)[None, :]).to(tl.float64)
        onehot = tl.where(mm[:, None], onehot, 0.0)
        precnt = tl.cumsum(onehot, axis=0) - onehot
        own = (tl.arange(0, DR)[None, :] == dd[:, None]).to(tl.float64)
        pre_d = tl.sum(precnt * own, axis=1)    # own-digit column only
        pos = (pos0 + pre_d).to(tl.int64)
        tl.store(dst_ptr + pos, kk, mask=mm)
        cnt = cnt + tl.sum(onehot, axis=0)      # advance running counter


def solve(input: torch.Tensor, output: torch.Tensor, n: int):
    N = n
    # keys as int32 (bit-exact uint32 pass-through)
    src = (input & 0xFFFFFFFF).to(torch.int32)
    dst = torch.empty_like(src)
    for shift in (0, 8, 16, 24):
        _radix_pass_kernel[(1,)](src, dst, N, shift, CH=1024, num_warps=8)
        src, dst = dst, src
    output.copy_(src.to(torch.int64))
