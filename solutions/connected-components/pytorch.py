# Connected components (LeetGPU #79) — pure PyTorch (no custom CUDA) on
# the GB10. Label propagation (min-label diffusion): labels init to the
# vertex id; each iteration, every edge (u,v) propagates min(label[u],
# label[v]) to BOTH endpoints via scatter_reduce amin; iterate until no
# label changes. Convergence in O(diameter) iterations (path-1000:
# ~1000 — acceptable; the perf shape's random graph has tiny diameter).
# Exact integer labels.
import torch


def solve(src: torch.Tensor, dst: torch.Tensor, labels: torch.Tensor,
          n: int, m: int):
    labels.copy_(torch.arange(n, device=labels.device, dtype=torch.int32))
    while True:
        lu = labels[src.long()]
        lv = labels[dst.long()]
        mn = torch.minimum(lu, lv)
        new = labels.clone()
        new.scatter_reduce_(0, src.long(), mn, reduce="amin", include_self=True)
        new.scatter_reduce_(0, dst.long(), mn, reduce="amin", include_self=True)
        if bool(torch.equal(new, labels)):
            break
        labels.copy_(new)
