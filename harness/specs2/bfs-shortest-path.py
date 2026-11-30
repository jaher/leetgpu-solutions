# Phase-2 spec: bfs-shortest-path (LeetGPU #46, hard).
# 4-direction BFS on a 0/1 grid; return steps or -1 (exact int).
# Start/end guaranteed free and in bounds; start == end -> 0.
# fp64-free — the reference is a plain deque BFS mirroring the CUDA
# spec. Cases mirror the CUDA spec: statement examples, start==end,
# 1x1, corridor, serpentine, random densities, walled (unreachable),
# moderate + perf shapes (reduced).
import torch


def _reference(grid, rows, cols, sr, sc, er, ec):
    if sr == er and sc == ec:
        return 0
    g = grid.cpu().tolist()
    from collections import deque
    dist = [-1] * (rows * cols)
    dist[sr * cols + sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            if g[nr * cols + nc] != 0:
                continue
            if dist[nr * cols + nc] != -1:
                continue
            dist[nr * cols + nc] = dist[r * cols + c] + 1
            if nr == er and nc == ec:
                return dist[nr * cols + nc]
            q.append((nr, nc))
    return -1


def cases():
    cases = []
    # out slot: a 1-element int32 tensor the solution must fill with
    # the path length (or -1) — the standard phase-2 out-buffer
    # convention for scalar results
    def _out():
        return torch.full((1,), -777, dtype=torch.int32, device="cuda")
    # statement example 1: answer 6
    g = torch.tensor([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0],
                     device="cuda")
    cases.append((g, 4, 4, 0, 0, 3, 3, _out()))
    # statement example 2: -1
    g = torch.tensor([0, 1, 0, 1, 1, 1, 0, 0, 0], device="cuda")
    cases.append((g, 3, 3, 0, 0, 0, 2, _out()))
    # start == end
    g = torch.tensor([0, 1, 0], device="cuda")
    cases.append((g, 1, 3, 0, 0, 0, 0, _out()))
    # 1x1
    g = torch.tensor([0], device="cuda")
    cases.append((g, 1, 1, 0, 0, 0, 0, _out()))
    # single-row corridor
    g = torch.zeros(64, dtype=torch.int64, device="cuda")
    cases.append((g, 1, 64, 0, 0, 0, 63, _out()))
    # serpentine (ring walls)
    rows, cols = 7, 7
    g = torch.ones(rows * cols, dtype=torch.int64, device="cuda")
    g[:cols] = 0
    g[6 * cols:7 * cols] = 0
    g[0::cols] = 0
    g[6::cols] = 0
    cases.append((g, rows, cols, 0, 0, 6, 6, _out()))
    gen = torch.Generator(device="cuda").manual_seed(46)
    # random 30%
    rows, cols = 100, 100
    g = (torch.rand(rows * cols, device="cuda", generator=gen) < 0.3).long()
    g[0] = 0
    g[rows * cols - 1] = 0
    cases.append((g, rows, cols, 0, 0, rows - 1, cols - 1, _out()))
    # walled (unreachable)
    rows, cols = 50, 50
    g = torch.zeros(rows * cols, dtype=torch.int64, device="cuda")
    g[25 * cols:26 * cols] = 1
    cases.append((g, rows, cols, 0, 0, rows - 1, cols - 1, _out()))
    # moderate 200x200 40%
    rows, cols = 200, 200
    g = (torch.rand(rows * cols, device="cuda", generator=gen) < 0.4).long()
    g[0] = 0
    g[rows * cols - 1] = 0
    cases.append((g, rows, cols, 0, 0, rows - 1, cols - 1, _out()))
    # perf shapes (reduced to 300x300)
    rows, cols = 300, 300
    g = (torch.rand(rows * cols, device="cuda", generator=gen) < 0.35).long()
    g[0] = 0
    g[rows * cols - 1] = 0
    cases.append((g, rows, cols, 0, 0, rows - 1, cols - 1, _out()))
    g = (torch.rand(rows * cols, device="cuda", generator=gen) < 0.15).long()
    g[0] = 0
    g[rows * cols - 1] = 0
    cases.append((g, rows, cols, 0, 0, rows - 1, cols - 1, _out()))
    return cases


def check(args):
    grid, rows, cols, sr, sc, er, ec, out = args
    got = int(out[0])
    return got == _reference(grid, rows, cols, sr, sc, er, ec)
