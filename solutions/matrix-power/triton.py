# Matrix power (LeetGPU #37) — Triton on the GB10 (sm_121).
# Binary exponentiation with repeated GEMMs (the matrix-multiplication
# winner: 64x64 tiles, tl.dot with input_precision="ieee" — fp32 ieee is
# REQUIRED, the tf32 default fails 1e-3 here). P=1 passthrough; scratch
# ping-pongs between two buffers.
import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, n,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < n
    nmask = rn < n
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, n, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < n
        a = tl.load(a_ptr + rm[:, None] * n + rk[None, :],
                    mask=mmask[:, None] & kmask[None, :], other=0.0)
        b = tl.load(b_ptr + rk[:, None] * n + rn[None, :],
                    mask=kmask[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * n + rn[None, :], acc,
             mask=mmask[:, None] & nmask[None, :])


def _mm(a: torch.Tensor, b: torch.Tensor, n: int) -> torch.Tensor:
    c = torch.empty(n, n, device=a.device, dtype=torch.float32)
    BM, BN, BK = 64, 64, 32
    grid = ((n + BM - 1) // BM, (n + BN - 1) // BN)
    _matmul_kernel[grid](a, b, c, n, BM=BM, BN=BN, BK=BK, num_warps=4)
    return c


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, p: int):
    # binary exponentiation; ping-pong scratch
    result = torch.eye(n, device=inp.device, dtype=torch.float32)
    base = inp.clone()
    pp = p
    while pp > 0:
        if pp & 1:
            result = _mm(result, base, n)
        pp >>= 1
        if pp > 0:
            base = _mm(base, base, n)
    out.copy_(result)
