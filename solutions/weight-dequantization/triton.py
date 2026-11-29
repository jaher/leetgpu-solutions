# Weight dequantization (LeetGPU #64) — Triton on the GB10 (sm_121).
# Each program handles a (BM, BN) output tile whose scale index is
# constant: floor(row0/T) == floor((row0+BM-1)/T) when BM divides T...
# not guaranteed for odd shapes, so index per-row/col: S[r//T, c//T]
# via strided gather (the gather is from a tiny S — L1-resident).
import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, SC, T,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    mask = mmask[:, None] & nmask[None, :]
    sr = rm // T
    sc = rn // T
    sv = tl.load(s_ptr + sr[:, None] * SC + sc[None, :], mask=mask, other=0.0)
    xv = tl.load(x_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], xv * sv, mask=mask)


def solve(x: torch.Tensor, s: torch.Tensor, y: torch.Tensor,
          m: int, n: int, tile_size: int):
    sc = (n + tile_size - 1) // tile_size
    BM, BN = 64, 64
    grid = ((m + BM - 1) // BM, (n + BN - 1) // BN)
    _dequant_kernel[grid](x, s, y, m, n, sc, tile_size, BM=BM, BN=BN)
