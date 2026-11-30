# DPO Sequence Loss (LeetGPU #108) — pure PyTorch (no custom CUDA) on
# the GB10. output[0] = mean(softplus(-z)), z = beta*(dp - dref).
# Stable softplus split (mirrors the fp64 harness reference): z >= 0
# -> log1p(exp(-z)); z < 0 -> -z + log1p(exp(z)) — the z < 0 branch
# overflows a naive exp(z) at |z| ~ 500. fp64 accumulation.
import torch


def solve(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor,
          chosen_ref_logps: torch.Tensor, rejected_ref_logps: torch.Tensor,
          output: torch.Tensor, beta: float, B: int):
    dpi = chosen_logps.double() - rejected_logps.double()
    dref = chosen_ref_logps.double() - rejected_ref_logps.double()
    z = beta * (dpi - dref)
    sp = torch.where(z >= 0, torch.log1p(torch.exp(-z)),
                     -z + torch.log1p(torch.exp(z)))
    output[0] = sp.mean()
