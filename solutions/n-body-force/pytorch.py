# N-body Gravitational Force (LeetGPU #101) — pure PyTorch (no custom
# CUDA) on the GB10. F_i = sum_j m_j (r_j - r_i)/(|r_j-r_i|^2+eps^2)^{3/2},
# eps=1e-3, self term zero naturally. Vectorized: pairwise diff tensor
# (N, N, 3) is too big at N=65536, so loop over bodies i (N <= 65536,
# each step an (N, 3) fused-multiply-reduce) — or chunk the i loop.
# fp32 with fp64-safe tolerance (1e-2). Output via copy_.
import torch

EPS2 = 1e-6  # (1e-3)^2


def solve(positions: torch.Tensor, masses: torch.Tensor,
          forces: torch.Tensor, N: int):
    p = positions
    m = masses
    total = torch.zeros(N, 3, device="cuda")
    for i in range(N):
        r = p - p[i]                                  # (N, 3)
        d2 = (r * r).sum(-1) + EPS2
        denom = d2 * torch.sqrt(d2)
        total[i] = (m[:, None] * r / denom[:, None]).sum(0)
    forces.copy_(total)
