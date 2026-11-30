# Multi-Agent Simulation (LeetGPU #14, hard) — PyTorch on the GB10.
# Boids flocking step: for each agent i, neighbors j != i with
# dist(i, j) < 5.0 (STRICT); v_avg = mean of neighbor velocities (own
# velocity if none); v_new = v + 0.05*(v_avg - v); p_new = p + v_new.
# Vectorized as one O(N^2) pairwise pass: fp64 distance matrix, self
# masked out, mean over the neighbor axis, then the update — all fp64
# to match the fp64 host reference, downcast once at the end.
import torch


def solve(agents: torch.Tensor, agents_next: torch.Tensor,
          n: int):
    a = agents.double()
    x = a[:, 0]
    y = a[:, 1]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx * dx + dy * dy
    nb = d2 < 25.0
    nb.fill_diagonal_(False)
    cnt = nb.sum(dim=1, keepdim=True)
    vsum = torch.matmul(nb.double(), a[:, 2:4])
    # rows with no neighbors keep their own velocity
    vavg = torch.where(cnt > 0, vsum / cnt.clamp(min=1), a[:, 2:4])
    vnew = a[:, 2:4] + 0.05 * (vavg - a[:, 2:4])
    pnew = a[:, 0:2] + vnew
    out = torch.cat([pnew, vnew], dim=1)
    agents_next.copy_(out.float())
