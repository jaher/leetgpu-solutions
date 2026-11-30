# Parallel merge (LeetGPU #71) — pure PyTorch (no custom CUDA) on the GB10.
# Stable argsort of the concatenation: sorted inputs + stable sort keeps
# A-block elements before B-block elements on exact ties — exactly the
# reference merge's A-first rule. Output via copy_.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          m: int, n: int):
    vals = torch.cat([a, b])
    order = torch.argsort(vals, stable=True)
    c.copy_(vals[order])
