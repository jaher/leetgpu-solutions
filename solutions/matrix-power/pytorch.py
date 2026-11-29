# Matrix power (LeetGPU #37) — pure PyTorch (no custom CUDA) on the GB10.
# Binary exponentiation with torch.mm (cuBLAS fp32); identity start,
# ping-pong via reassignment. Output via copy_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, p: int):
    result = torch.eye(n, device=inp.device, dtype=torch.float32)
    base = inp.clone()
    pp = p
    while pp > 0:
        if pp & 1:
            result = result @ base
        pp >>= 1
        if pp > 0:
            base = base @ base
    out.copy_(result)
