# Segmented exclusive prefix sum (LeetGPU #70) — pure PyTorch (no custom
# CUDA) on the GB10. Global exclusive cumsum minus each segment's start
# offset: seg ids = cumsum(flags)-1; starts = gc at the flag positions;
# out = gc - starts[seg]. All fp64 (exact vs the serial reference to
# ~1e-12, well inside 1e-3); output via copy_.
import torch


def solve(values: torch.Tensor, flags: torch.Tensor, out: torch.Tensor,
          n: int):
    vd = values.double()
    seg = torch.cumsum(flags.double(), 0).long() - 1
    gc = torch.cumsum(vd, 0) - vd
    start_pos = torch.nonzero(flags == 1, as_tuple=False).view(-1)
    starts = gc[start_pos]
    res = gc - starts[seg]
    out.copy_(res.float())
