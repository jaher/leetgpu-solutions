# 2D convolution (LeetGPU #10) — pure PyTorch (no custom CUDA) on the GB10.
# Valid cross-correlation via F.conv2d (single channel — cuDNN picks the
# implicit-GEMM/Winograd path). cuDNN's fp32 conv may use TF32 on this arch
# (measured ~7e-3 error on the 3072x3072 perf case vs fp64, over the 1e-4
# bar), so conv runs with allow_tf32=False; output written via copy_.
import torch
import torch.nn.functional as F


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_rows: int, input_cols: int, kernel_rows: int, kernel_cols: int):
    with torch.backends.cudnn.flags(allow_tf32=False):
        ref = F.conv2d(inp.view(1, 1, input_rows, input_cols),
                       k.view(1, 1, kernel_rows, kernel_cols))
    out.copy_(ref.view_as(out))
