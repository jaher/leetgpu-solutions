# Max subarray sum (LeetGPU #51) — pure PyTorch (no custom CUDA) on the
# GB10. max over windows of EXACTLY W elements. Prefix-sum route, all
# int64 (exact): cs = torch.cumsum(x.long(), 0) on device; window sums
# win(k) = cs[k+W-1] - cs[k-1] via clone/slice; global max via torch.max.
# Output via fill_.
import torch
import triton
import triton.language as tl


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, window_size: int):
    w = window_size
    # prefix sums in int64 on device (torch.cumsum — exact for int64)
    cs = torch.cumsum(inp.long(), 0)
    # window sums: win(k) for k in [0, n-w]: cs[k+w-1] - (cs[k-1] if k else 0)
    sums = cs[w - 1:].clone()
    sums[1:] -= cs[:n - w]
    out.fill_(int(sums.max().item()))
