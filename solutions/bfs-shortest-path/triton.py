# BFS shortest path (LeetGPU #46, hard) — Triton on the GB10
# (sm_121). Level-synchronous BFS with the FRONTIER-FREE formulation:
# no atomics, no compaction — each level shifts the whole dist plane
# in the 4 directions and relaxes unvisited free cells with
# min(shifted)+1 (a cell claimed at level L by any neighbor gets L+1;
# the first claim is optimal by BFS). Grid up to 1000x1000 fits one
# program launch (thread per cell, BLOCK-wide tiles); host loop
# stops when dist[end] is set or nothing changed. O(diameter) stages
# of O(cells) work — the wave expands through the grid.
import torch
import triton
import triton.language as tl


@triton.jit
def _relax_kernel(grid_ptr, dist_ptr, rows, cols, changed_ptr,
                  end_cell, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < rows * cols
    r = offs // cols
    c = offs % cols
    d = tl.load(dist_ptr + offs, mask=m, other=2147483647)
    INF: tl.constexpr = 2147483647
    # 4 neighbor dists (INF when out of bounds)
    up = tl.load(dist_ptr + offs - cols,
                 mask=m & (r > 0), other=INF)
    dn = tl.load(dist_ptr + offs + cols,
                 mask=m & (r < rows - 1), other=INF)
    lf = tl.load(dist_ptr + offs - 1,
                 mask=m & (c > 0), other=INF)
    rt = tl.load(dist_ptr + offs + 1,
                 mask=m & (c < cols - 1), other=INF)
    best = tl.minimum(tl.minimum(up, dn), tl.minimum(lf, rt))
    free = tl.load(grid_ptr + offs, mask=m, other=1) == 0
    nd = tl.where(free & (best + 1 < d), best + 1, d)
    tl.store(dist_ptr + offs, nd, mask=m)
    # convergence flag: any change this stage (benign duplicate store
    # of 1 — no atomics needed)
    changed = nd != d
    tl.store(changed_ptr + offs, changed.to(tl.int32), mask=m)


def solve(grid: torch.Tensor, rows: int, cols: int, start_row: int,
          start_col: int, end_row: int, end_col: int,
          out: torch.Tensor):
    n = rows * cols
    INF = n + 1
    dist = torch.full((n,), INF, dtype=torch.int32, device="cuda")
    dist[start_row * cols + start_col] = 0
    if start_row == end_row and start_col == end_col:
        out[0] = 0
        return
    end_cell = end_row * cols + end_col
    changed = torch.zeros(n, dtype=torch.int32, device="cuda")
    ggrid = grid.to(torch.int32).contiguous()
    BLK = 1024
    while True:
        changed.zero_()
        _relax_kernel[((n + BLK - 1) // BLK,)](ggrid, dist, rows, cols,
                                               changed, end_cell, BLK=BLK,
                                               num_warps=4)
        if int(dist[end_cell]) != INF:
            out[0] = int(dist[end_cell])
            return
        if int(changed.sum()) == 0:
            out[0] = -1
            return
