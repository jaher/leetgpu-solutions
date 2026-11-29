# Rotary positional embedding (LeetGPU #61) — pure PyTorch on the GB10.
# out = Q*cos + rotate_half(Q)*sin; rotate_half = [-Q[D/2:], Q[:D/2]].
import torch


def solve(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
          out: torch.Tensor, m: int, d: int):
    x1 = q[..., : d // 2]
    x2 = q[..., d // 2:]
    # first half: x1*cos1 - x2*sin1 ; second half: x2*cos2 + x1*sin2
    h = d // 2
    out[:, :h] = x1 * cos[:, :h] - x2 * sin[:, :h]
    out[:, h:] = x2 * cos[:, h:] + x1 * sin[:, h:]
