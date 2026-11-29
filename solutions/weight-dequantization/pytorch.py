# Weight dequantization (LeetGPU #64) — pure PyTorch on the GB10.
# Y = X * S_expanded; the scale for element (i, j) is S[i//T, j//T].
import torch


def solve(x: torch.Tensor, s: torch.Tensor, y: torch.Tensor,
          m: int, n: int, tile_size: int):
    y.copy_(x * s.repeat_interleave(tile_size, dim=0)[:m, :]
            .repeat_interleave(tile_size, dim=1)[:, :n])
