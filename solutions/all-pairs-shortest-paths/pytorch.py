# All-pairs shortest paths (LeetGPU #73, hard) — PyTorch on the GB10.
# Floyd-Warshall, vectorized: for each k in order, the full-matrix
# relaxation d = min(d, d[:, k:k+1] + d[k:k+1, :]) is ONE broadcast
# op (the k loop is inherently sequential — step k+1 reads step k's
# output — so N kernel launches, each O(N^2) parallel). IEEE inf
# semantics carry the no-edge algebra (inf + x = inf, min keeps
# inf). fp64 intermediate to match the reference; downcast at the
# end.
import torch


def solve(dist: torch.Tensor, output: torch.Tensor, n: int):
    ref = dist.double().clone()
    for k in range(n):
        cand = ref[:, k:k + 1] + ref[k:k + 1, :]
        ref = torch.minimum(ref, cand)
    output.copy_(ref.float())
