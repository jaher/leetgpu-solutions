# 2D convolution (LeetGPU #10) — pure PyTorch (no custom CUDA) on the GB10.
# Valid cross-correlation via as_strided over the input (a (OR, OC, KR, KC)
# window view — no copy) and one einsum against the (KR, KC) kernel. This
# beats cuDNN's fp32 conv on GB10 (~83 ms vs 92-156 ms at the perf shape,
# where cuDNN's non-TF32 path falls off its fast kernels); fp32 accumulation
# in a fixed order lands ~1e-5 from the no-TF32 reference (1e-4 tol).
import torch


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_rows: int, input_cols: int, kernel_rows: int, kernel_cols: int):
    orows = input_rows - kernel_rows + 1
    ocols = input_cols - kernel_cols + 1
    win = inp.as_strided((orows, ocols, kernel_rows, kernel_cols),
                         (input_cols, 1, input_cols, 1))
    out.copy_(torch.einsum('rsmn,mn->rs', win, k))
