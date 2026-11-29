# Nearest neighbor (LeetGPU #38) — pure PyTorch (no custom CUDA) on the
# GB10. Pairwise squared distances via cdist, diagonal = +inf (excludes
# self), argmin over dim 1 (torch.argmin returns the FIRST minimal index
# — lowest j on ties, matching the harness). Exact integer output via
# copy_.
import torch


def solve(points: torch.Tensor, indices: torch.Tensor, n: int):
    pts = points.view(n, 3).float()
    d2 = torch.cdist(pts, pts, p=2) ** 2
    d2.fill_diagonal_(float("inf"))
    indices.copy_(d2.argmin(dim=1).to(torch.int32))
