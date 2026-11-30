# K-means clustering (LeetGPU #20, hard) — PyTorch on the GB10.
# Lloyd's algorithm, vectorized: assign = fp32 squared-distance
# argmin over the (n, k) matrix with strict argmin semantics (torch
# argmin returns the FIRST minimum — ties to the lowest index,
# matching the CUDA reference); update = fp64 scatter_add means,
# empty clusters keep their previous centroid. Loop max_iterations
# times with early stop when no label changed; the update runs even
# on the no-change pass (final centroids = means of the final
# labels), matching the CUDA kernel's order.
import torch


def solve(data_x: torch.Tensor, data_y: torch.Tensor,
          initial_centroid_x: torch.Tensor, initial_centroid_y: torch.Tensor,
          labels: torch.Tensor, final_centroid_x: torch.Tensor,
          final_centroid_y: torch.Tensor, sample_size: int, k: int,
          max_iterations: int):
    n = sample_size
    xd = data_x.double()
    yd = data_y.double()
    cxd = initial_centroid_x.double().clone()
    cyd = initial_centroid_y.double().clone()
    lab = torch.zeros(n, dtype=torch.int64, device="cuda")
    ones = torch.ones(n, dtype=torch.float64, device="cuda")
    for it in range(max_iterations):
        # assign: (n, k) squared distances, argmin (ties -> lowest)
        d = (xd[:, None] - cxd[None, :]) ** 2 + \
            (yd[:, None] - cyd[None, :]) ** 2
        new_lab = d.argmin(dim=1)
        changed = not torch.equal(new_lab, lab)
        lab = new_lab
        # update: fp64 means per cluster; empty keeps previous
        cnt = torch.zeros(k, dtype=torch.float64, device="cuda")
        sx = torch.zeros(k, dtype=torch.float64, device="cuda")
        sy = torch.zeros(k, dtype=torch.float64, device="cuda")
        cnt.scatter_add_(0, lab, ones)
        sx.scatter_add_(0, lab, xd)
        sy.scatter_add_(0, lab, yd)
        nz = cnt > 0
        cxd = torch.where(nz, sx / cnt.clamp(min=1), cxd)
        cyd = torch.where(nz, sy / cnt.clamp(min=1), cyd)
        if not changed:
            break
    labels.copy_(lab.to(torch.int32))
    final_centroid_x.copy_(cxd.float())
    final_centroid_y.copy_(cyd.float())
