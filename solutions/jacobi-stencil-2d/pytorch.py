# 2D Jacobi stencil (LeetGPU #69) — pure PyTorch (no custom CUDA) on the
# GB10. Interior via padded shifted adds (all out=/in-place capable);
# boundary copied with a masked assign. Output via copy_ of the composed
# tensor.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, rows: int, cols: int):
    res = inp.clone()
    if rows > 2 and cols > 2:
        res[1:-1, 1:-1] = 0.25 * (inp[:-2, 1:-1] + inp[2:, 1:-1]
                                  + inp[1:-1, :-2] + inp[1:-1, 2:])
    out.copy_(res)
