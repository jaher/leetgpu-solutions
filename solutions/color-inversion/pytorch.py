# Color inversion (LeetGPU #7) — pure PyTorch (no custom CUDA) on the GB10.
# IN-PLACE: invert RGB channels (0-2) of a uint8 RGBA image, keep alpha.
import torch


def solve(image: torch.Tensor, width: int, height: int):
    v = image.view(height, width, 4)
    v[:, :, :3] = 255 - v[:, :, :3]
