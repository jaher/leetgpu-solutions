# INT4 Weight-Only Quantized MatMul (LeetGPU #81) — pure PyTorch (no
# custom CUDA) on the GB10. Unpack nibbles (high = even k, low = odd k),
# dequantize group-wise, fp16 matmul. Output via copy_.
import torch


def solve(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor,
          y: torch.Tensor, M: int, N: int, K: int, group_size: int):
    hi = (w_q.int() >> 4) & 0xF          # w[n, 2i]   (even k)
    lo = w_q.int() & 0xF                 # w[n, 2i+1] (odd k)
    nib = torch.stack([hi, lo], dim=-1).reshape(N, K)
    w = (nib - 8).half() * scales.repeat_interleave(group_size, dim=1)
    y.copy_((x @ w.t()))
