# Simple inference (LeetGPU #41) — Triton on the GB10 (sm_121).
# A Linear layer: out = inp @ W.T + b. The weights arrive as an nn.Linear's
# parameters, so extract them and run a GEMM — one program per (BLOCK_M,
# BLOCK_N) output tile, fp32 ieee dot (the tf32 default fails 1e-5 here too).
import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, o_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   HAS_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    # W is (out, in) row-major; we need W.T tiles (K x N): w_ptr + rn*K + rk,
    # transposed in registers via tl.trans
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(k0 + rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, w, acc, input_precision="ieee")
        x_ptrs += BK
        w_ptrs += BK
    if HAS_BIAS:
        b = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
        acc += b[None, :]
    o_ptrs = o_ptr + rm[:, None] * N + rn[None, :]
    tl.store(o_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def solve(inp: torch.Tensor, model, out: torch.Tensor):
    w = model.weight
    b = model.bias if model.bias is not None else None
    m, k = inp.shape
    n = w.shape[0]
    BM, BN, BK = 64, 128, 32
    grid = ((m + BM - 1) // BM, (n + BN - 1) // BN)
    _linear_kernel[grid](inp, w, b if b is not None else inp, out,
                         m, n, k, BM=BM, BN=BN, BK=BK,
                         HAS_BIAS=b is not None, num_warps=4, num_stages=3)
