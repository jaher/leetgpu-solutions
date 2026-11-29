# 1D convolution (LeetGPU #9) — Triton on the GB10 (sm_121).
# Cross-correlation, VALID padding: out[i] = sum_j in[i+j]*k[j].
# One program per BLOCK outputs; each loads a (BLOCK, K)-shaped input
# window via strided pointers and reduces. K is a runtime arg (up to
# 2047 in the perf shape), so the j-loop runs over K in BK chunks with
# tl.dot for the reduction (fp32 ieee — the tf32 default fails 1e-4).
import torch
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, k_ptr, o_ptr, n_in, k_size, n_out,
                   BLOCK: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    omask = offs < n_out
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, k_size, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < k_size
        # (BLOCK, BK) window tile: x[offs + rk]
        w = tl.load(x_ptr + offs[:, None] + rk[None, :],
                    mask=omask[:, None] & kmask[None, :], other=0.0)
        kv = tl.load(k_ptr + rk, mask=kmask, other=0.0)
        acc += tl.sum(w * kv[None, :], axis=1)
    tl.store(o_ptr + offs, acc, mask=omask)


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_size: int, kernel_size: int):
    n_out = input_size - kernel_size + 1
    BLOCK = 512
    BK = 32
    grid = ((n_out + BLOCK - 1) // BLOCK,)
    _conv1d_kernel[grid](inp, k, out, input_size, kernel_size, n_out,
                         BLOCK=BLOCK, BK=BK, num_warps=4)
