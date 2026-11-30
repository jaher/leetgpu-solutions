# All-pairs shortest paths (LeetGPU #73, hard) — Triton on the GB10
# (sm_121). One kernel launch per k (2048 max — the k loop is
# inherently sequential); each launch is a 2D grid over (i, j) tiles,
# thread per cell: d[i][j] = min(d[i][j], d[i][k] + d[k][j]). Row
# d[i][k] and column d[k][j] are broadcast reads (L2-hot). The
# classic intra-launch hazard is SAFE by FW construction: cells
# (i,k) and (k,j) are never modified during step k (d[k][k] = 0
# makes both relax to themselves). IEEE inf carries the no-edge
# algebra. fp32 accumulate per cell (the reference adds along paths
# in double but the tolerance 1e-3 + 1e-4 rel is an fp32-chain
# class); the k-order semantics are exact.
import torch
import triton
import triton.language as tl


@triton.jit
def _relax_kernel(d_ptr, n, k):
    pj = tl.program_id(0)
    pi = tl.program_id(1)
    j = pj * 64 + tl.arange(0, 64)
    i = pi * 64 + tl.arange(0, 64)
    jm = j < n
    im = i < n
    # (BM, BN) tile of d
    mask = im[:, None] & jm[None, :]
    dij = tl.load(d_ptr + i[:, None] * n + j[None, :], mask=mask,
                  other=float("inf"))
    dik = tl.load(d_ptr + i * n + k, mask=im, other=float("inf"))
    dkj = tl.load(d_ptr + k * n + j, mask=jm, other=float("inf"))
    cand = dik[:, None] + dkj[None, :]
    nd = tl.minimum(dij, cand)
    tl.store(d_ptr + i[:, None] * n + j[None, :], nd, mask=mask)


def solve(dist: torch.Tensor, output: torch.Tensor, n: int):
    d = dist.clone()
    for k in range(n):
        _relax_kernel[((n + 63) // 64, (n + 63) // 64)](d, n, k,
                                                        num_warps=4)
    output.copy_(d)
