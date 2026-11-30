# Hadamard Transform (LeetGPU #103) — Triton on the GB10 (sm_121).
# One program per row: log2(N) in-register butterfly stages via
# tl.gather on the row register tensor (partner index j^h computed
# from the lane index), then / sqrt(N) and store. N <= 4096 fits in
# registers at BN=4096 lanes.
import torch
import triton
import triton.language as tl


@triton.jit
def _hadamard_kernel(x_ptr, o_ptr, N, BN: tl.constexpr):
    row = tl.program_id(0)
    r = tl.arange(0, BN)
    m = r < N
    y = tl.load(x_ptr + row * N + r, mask=m, other=0.0)
    h = 1
    while h < N:
        # partner lane: r ^ h — XOR on the lane index vector
        partner = r ^ h
        partner = tl.minimum(partner, BN - 1)
        yp = tl.gather(y, partner, 0)
        is_right = (r & h) != 0
        y = tl.where(m, tl.where(is_right, yp - y, y + yp), y)
        h <<= 1
    tl.store(o_ptr + row * N + r, y / tl.sqrt(N * 1.0), mask=m)


def solve(x: torch.Tensor, output: torch.Tensor, B: int, N: int):
    BN = max(1024, N)
    _hadamard_kernel[(B,)](x, output, N, BN=BN, num_warps=8)
