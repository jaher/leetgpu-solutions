# Grouped GEMM (LeetGPU #99) — Triton on the GB10 (sm_121). One program
# per (group-row-tile, n-tile): the group is derived from the row tile
# by scanning group_offsets on the host-side grid construction — each
# program gets (row base, row count, group id) baked in as arguments,
# so the kernel itself is a plain GEMM tile over [s, e) x N with B[g]
# as the weight. fp32 ieee dot (tf32 default fails the 1e-4 bar).
import torch
import triton
import triton.language as tl


@triton.jit
def _gmm_tile(a_ptr, b_ptr, c_ptr, s, e, g, K, N,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)
    rm = tl.program_id(1) * BM + tl.arange(0, BM) + s
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < e
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        av = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                     mask=mmask[:, None] & km[None, :], other=0.0)
        bv = tl.load(b_ptr + (g * K + rk[:, None]) * N + rn[None, :],
                     mask=km[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mmask[:, None] & nmask[None, :])


def solve(a: torch.Tensor, b: torch.Tensor, group_offsets: torch.Tensor,
          c: torch.Tensor, G: int, M_total: int, K: int, N: int):
    BM, BN, BK = 16, 32, 64
    ol = group_offsets.tolist()
    for g in range(G):
        s, e = ol[g], ol[g + 1]
        if e > s:
            grid = ((N + BN - 1) // BN, (e - s + BM - 1) // BM)
            _gmm_tile[grid](a, b, c, s, e, g, K, N, BM=BM, BN=BN, BK=BK,
                            num_warps=4)
