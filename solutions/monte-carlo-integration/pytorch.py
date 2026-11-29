# Monte Carlo integration (LeetGPU #35) — pure PyTorch (no custom CUDA) on
# the GB10. result = (b-a) * mean(y). torch.sum reduces in fp32 with tree
# order — error at N=10M/|y|<=1000 is ~1e-3, well inside the 0.01+0.01|ref|
# tolerance (verified against the fp64 reference). Output via fill_ (scalar
# buffer; no out= form for a mean-scaled scalar).
import torch


def solve(y_samples: torch.Tensor, result: torch.Tensor,
          a: float, b: float, n_samples: int):
    s = y_samples.sum()
    result.fill_(float((b - a)) * float(s.item()) / n_samples)
