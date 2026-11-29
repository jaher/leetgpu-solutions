# 3D convolution (LeetGPU #11) — pure PyTorch (no custom CUDA) on the GB10.
# Valid 3-D cross-correlation via F.conv3d (single channel). cuDNN's fp32
# conv3d uses TF32 here (measured ~5.4e-3 error vs fp64 on the 256x128x128
# perf case, over the 1e-4 bar), so conv runs with allow_tf32=False —
# measured ~3.4e-6 with the flag off. Output written via copy_.
import torch
import torch.nn.functional as F


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_depth: int, input_rows: int, input_cols: int,
          kernel_depth: int, kernel_rows: int, kernel_cols: int):
    with torch.backends.cudnn.flags(allow_tf32=False):
        ref = F.conv3d(inp.view(1, 1, input_depth, input_rows, input_cols),
                       k.view(1, 1, kernel_depth, kernel_rows, kernel_cols))
    out.copy_(ref.view_as(out))
