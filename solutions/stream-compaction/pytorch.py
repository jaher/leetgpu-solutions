# Stream compaction (LeetGPU #72) — pure PyTorch (no custom CUDA) on the
# GB10. Boolean-mask indexing keeps order; write into the pre-zeroed out
# via narrow slice assignment (out[k:] stays zero). Exact.
import torch


def solve(a: torch.Tensor, out: torch.Tensor, n: int):
    sel = a[a > 0]
    k = sel.numel()
    out[:k] = sel
