# Max subarray sum (LeetGPU #51) — Triton on the GB10 (sm_121).
# max over windows of EXACTLY W elements. Two Triton kernels over an
# int64 prefix-sum array (built with torch.cumsum — exact):
#   1. _winmax_kernel: each program handles a block of window-end
#      positions, computing win(i) = cs[i] - cs[i-W] and tracking the
#      block max (int64),
#   2. host folds the per-block maxes.
import torch
import triton
import triton.language as tl


@triton.jit
def _winmax_kernel(cs_ptr, maxes_ptr, n, w, NB, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # window-end positions i in [w-1, n); block pid owns a BLOCK slice
    i0 = (w - 1) + pid * BLOCK
    offs = i0 + tl.arange(0, BLOCK)
    imask = offs < n
    cs_i = tl.load(cs_ptr + offs, mask=imask, other=0)
    # cs[i-W] for i >= w; for i == w-1 the subtracted value is 0
    im = offs - w
    cs_im = tl.load(cs_ptr + im, mask=imask & (im >= 0), other=0)
    win = cs_i - cs_im
    tl.store(maxes_ptr + pid, tl.max(tl.where(imask, win, -(1 << 62))))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, window_size: int):
    w = window_size
    cs = torch.cumsum(inp.long(), 0)
    nwin = n - w + 1
    BLOCK = 1024
    nb = (nwin + BLOCK - 1) // BLOCK
    maxes = torch.empty(nb, device=inp.device, dtype=torch.int64)
    _winmax_kernel[(nb,)](cs, maxes, n, w, nb, BLOCK=BLOCK, num_warps=4)
    out.fill_(int(maxes.max().item()))
