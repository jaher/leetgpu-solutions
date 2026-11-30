# BFS shortest path (LeetGPU #46, hard) — PyTorch on the GB10.
# Level-synchronous BFS, frontier-free formulation: instead of
# compacted frontiers (needs atomics/tickets), each level expands ALL
# frontier cells via a boolean mask — dist[frontier] is selected by
# (dist == level) & free — and takes the minimum over the 4 neighbor
# shifts. Shifting a (rows, cols) dist plane in each of 4 directions
# and relaxing unvisited free cells gives exact level-synchronous
# semantics without any scatter: a cell claimed at level L by ANY
# neighbor gets L+1 (BFS property: first claim is optimal). Loop
# until dist[end] set or no change. O(levels * cells) launches —
# levels <= cells, but grid diameters are ~O(rows+cols), so ~1000
# launches at the perf shape, each trivially parallel.
import torch


def solve(grid: torch.Tensor, rows: int, cols: int, start_row: int,
          start_col: int, end_row: int, end_col: int,
          out: torch.Tensor):
    free = (grid.view(rows, cols) == 0)
    INF = rows * cols + 1
    dist = torch.full((rows, cols), INF, dtype=torch.int32, device="cuda")
    dist[start_row, start_col] = 0
    if start_row == end_row and start_col == end_col:
        out[0] = 0
        return
    while True:
        # neighbors of cells with finite dist: shift in 4 directions
        shifted = torch.full_like(dist, INF)
        shifted[1:, :] = torch.minimum(shifted[1:, :], dist[:-1, :])
        shifted[:-1, :] = torch.minimum(shifted[:-1, :], dist[1:, :])
        shifted[:, 1:] = torch.minimum(shifted[:, 1:], dist[:, :-1])
        shifted[:, :-1] = torch.minimum(shifted[:, :-1], dist[:, 1:])
        new = torch.where(free & (shifted < dist), shifted + 1, dist)
        if int(new[end_row, end_col]) != INF:
            out[0] = int(new[end_row, end_col])
            return
        if torch.equal(new, dist):
            out[0] = -1
            return
        dist = new
