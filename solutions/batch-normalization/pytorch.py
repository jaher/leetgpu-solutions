# Batch normalization (LeetGPU #40) — pure PyTorch (no custom CUDA) on the
# GB10. Per-channel mean + biased var in fp64 (matching the reference
# arithmetic), then the affine normalize composed from out=-capable ops
# (sub -> mul -> mul(invstd) -> add — all have out= or in-place forms;
# the normalize MULTIPLIES by 1/sqrt(var+eps), not divides).
# F.batch_norm's fp32 path also fits 1e-4, but the explicit fp64 stats
# mirror the harness loop exactly.
import torch


def solve(inp: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
          out: torch.Tensor, n: int, c: int, eps: float):
    xd = inp.double()
    mean = xd.mean(dim=0)
    var = ((xd - mean) ** 2).sum(dim=0) / n
    invstd = 1.0 / torch.sqrt(var + eps)
    # fp32 elementwise with out= composition
    torch.sub(inp, mean.float(), out=out)
    out.mul_(gamma)
    out.mul_(invstd.float())
    out.add_(beta)
