# Nearest neighbor (LeetGPU #38) — Triton on the GB10 (sm_121).
# indices[i] = argmin_{j != i} |p_i - p_j|^2, exact integer output, ties ->
# lowest j. One program per query i (BLOCK=1); the j-scan is a
# (BLOCK_J,)-lane masked min+argmin reduce per chunk of candidates —
# tl.min with return_indices ties handled by chunked strict-greater
# folding (first-seen wins = lowest j).
import torch
import triton
import triton.language as tl


@triton.jit
def _nn_kernel(p_ptr, o_ptr, n, BLOCK_J: tl.constexpr):
    i = tl.program_id(0)
    xi = tl.load(p_ptr + 3 * i + 0)
    yi = tl.load(p_ptr + 3 * i + 1)
    zi = tl.load(p_ptr + 3 * i + 2)
    best = float("inf")
    best_j = 0
    for j0 in range(0, n, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jmask = j < n
        dx = tl.load(p_ptr + 3 * j + 0, mask=jmask, other=0.0) - xi
        dy = tl.load(p_ptr + 3 * j + 1, mask=jmask, other=0.0) - yi
        dz = tl.load(p_ptr + 3 * j + 2, mask=jmask, other=0.0) - zi
        d = dx * dx + dy * dy + dz * dz
        # exclude j == i and padding: set to +inf
        d = tl.where(jmask & (j != i), d, float("inf"))
        cmin = tl.min(d)
        # lowest-index winner among the chunk's ties: index of first min
        cidx = tl.min(tl.where(d == cmin, j, 1 << 30))
        if cmin < best:
            best = cmin
            best_j = cidx
    tl.store(o_ptr + i, best_j)


def solve(points: torch.Tensor, indices: torch.Tensor, n: int):
    BLOCK_J = 1024
    _nn_kernel[(n,)](points, indices, n, BLOCK_J=BLOCK_J, num_warps=4)
