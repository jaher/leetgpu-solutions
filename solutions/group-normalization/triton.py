# Group Normalization (LeetGPU #105) — Triton on the GB10 (sm_121).
# One program per (batch, group): the group's (C/G)*H*W elements are
# contiguous rows — pass 1 accumulates sum and sum-of-squares in fp32
# over chunked loads (E[x^2] - mean^2 form matching the reference),
# then a second sweep normalizes and applies gamma/beta. G*C/G = C so
# gamma/beta index by channel = g*cg + c.
import torch
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, gm_ptr, bt_ptr, y_ptr, C, HW, cg, eps,
               BG: tl.constexpr):
    n = tl.program_id(0)
    g = tl.program_id(1)
    base = (n * C + g * cg) * HW
    cnt = cg * HW
    rg = tl.arange(0, BG)
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for i0 in range(0, cnt, BG):
        ii = i0 + rg
        im = ii < cnt
        v = tl.load(x_ptr + base + ii, mask=im, other=0.0)
        s += tl.sum(v, axis=0)
        ss += tl.sum(v * v, axis=0)
    mean = s / cnt
    var = ss / cnt - mean * mean
    inv = 1.0 / tl.sqrt(var + eps)
    for i0 in range(0, cnt, BG):
        ii = i0 + rg
        im = ii < cnt
        v = tl.load(x_ptr + base + ii, mask=im, other=0.0)
        c = ii // HW                      # channel within group
        gm = tl.load(gm_ptr + g * cg + c, mask=im, other=0.0)
        bt = tl.load(bt_ptr + g * cg + c, mask=im, other=0.0)
        tl.store(y_ptr + base + ii, (v - mean) * inv * gm + bt, mask=im)


def solve(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
          Y: torch.Tensor, N: int, C: int, H: int, W: int, G: int,
          eps: float):
    HW = H * W
    cg = C // G
    BG = 1024
    _gn_kernel[(N, G)](X, gamma, beta, Y, C, HW, cg, eps, BG=BG,
                       num_warps=8)
