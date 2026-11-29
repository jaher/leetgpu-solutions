# Gaussian blur (LeetGPU #28) — pure PyTorch (no custom CUDA) on the GB10.
# conv2d with SAME padding (k//2), single channel, arbitrary kernel.
# F.pad the input by (pw, kw-1-pw, ph, kh-1-ph) then F.conv2d VALID —
# exactly the reference formula (k//2 shift, zero padding). conv runs
# with cudnn allow_tf32=False (TF32 conv measured over the bar on the
# 2d-convolution spec); output written via copy_.
import torch
import torch.nn.functional as F


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_rows: int, input_cols: int, kernel_rows: int, kernel_cols: int):
    ph = kernel_rows // 2
    pw = kernel_cols // 2
    padded = F.pad(inp, (pw, kernel_cols - 1 - pw, ph, kernel_rows - 1 - ph))
    with torch.backends.cudnn.flags(allow_tf32=False):
        ref = F.conv2d(padded.view(1, 1, *padded.shape),
                       k.view(1, 1, kernel_rows, kernel_cols))
    out.copy_(ref.view_as(out))
