# Integral image (LeetGPU #77) — pure PyTorch (no custom CUDA) on the
# GB10. Row scan then column scan via torch.cumsum (fp32, same order as
# the harness reference); output via copy_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, h: int, w: int):
    res = torch.cumsum(inp, dim=1)
    res = torch.cumsum(res, dim=0)
    out.copy_(res)
