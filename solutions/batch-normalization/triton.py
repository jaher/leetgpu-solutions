# Batch normalization (LeetGPU #40) — Triton on the GB10 (sm_121).
# Per-channel batchnorm over (N, C): biased var, eps inside sqrt.
# Two-pass like the phase-1 CUDA winner: stats kernel (one program per
# channel, strided fp64 mean/var accumulation), then an elementwise
# normalize kernel (one program per row-chunk, BLOCK_C lanes per row).
import torch
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(x_ptr, mean_ptr, invstd_ptr, n, C, eps, BLOCK_N: tl.constexpr):
    c = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_N)
    s = tl.zeros((BLOCK_N,), dtype=tl.float64)
    s2 = tl.zeros((BLOCK_N,), dtype=tl.float64)
    for i0 in range(0, n, BLOCK_N):
        i = i0 + lanes
        m = i < n
        v = tl.load(x_ptr + i * C + c, mask=m, other=0.0).to(tl.float64)
        s += v
        s2 += v * v
    mean = tl.sum(s) / n
    var = tl.sum(s2) / n - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(invstd_ptr + c, 1.0 / tl.sqrt(var + eps))


@triton.jit
def _norm_kernel(x_ptr, g_ptr, b_ptr, mean_ptr, invstd_ptr, o_ptr,
                 n, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    x = tl.load(x_ptr + row * C + cols, mask=cmask, other=0.0)
    g = tl.load(g_ptr + cols, mask=cmask, other=1.0)
    b = tl.load(b_ptr + cols, mask=cmask, other=0.0)
    mean = tl.load(mean_ptr + cols, mask=cmask, other=0.0)
    invstd = tl.load(invstd_ptr + cols, mask=cmask, other=0.0)
    o = g * (x - mean) * invstd + b
    tl.store(o_ptr + row * C + cols, o, mask=cmask)


def solve(inp: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
          out: torch.Tensor, n: int, c: int, eps: float):
    BLOCK_C = max(triton.next_power_of_2(c), 16)
    mean = torch.empty(c, device=inp.device, dtype=torch.float64)
    invstd = torch.empty(c, device=inp.device, dtype=torch.float64)
    _stats_kernel[(c,)](inp, mean, invstd, n, c, eps,
                        BLOCK_N=1024, num_warps=4)
    _norm_kernel[(n,)](inp, gamma, beta, mean, invstd, out, n, c,
                       BLOCK_C=BLOCK_C, num_warps=4)
