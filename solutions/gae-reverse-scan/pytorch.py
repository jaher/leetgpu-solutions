# GAE Reverse Scan (LeetGPU #110) — pure PyTorch (no custom CUDA) on
# the GB10. delta vectorized (zero bootstrap at t=S-1), then a
# division-free RIGHT-to-left doubling scan over the associative pair
# op (d1,c1)⊕(d2,c2) = (d1 + c1·d2, c1·c2): at step off every position
# t < S-off absorbs the window to its right, d[t] += cc[t]·d[t+off],
# cc[t] *= cc[t+off] (positions with no right partner keep their
# window). fp32.
import torch


def solve(rewards: torch.Tensor, values: torch.Tensor,
          advantages: torch.Tensor, gamma: float, lam: float,
          B: int, S: int):
    c = gamma * lam
    nv = torch.zeros_like(values)
    nv[:, :-1] = values[:, 1:]
    delta = rewards + gamma * nv - values
    d = delta.clone()
    cc = torch.full_like(delta, c)
    off = 1
    while off < S:
        d[:, :S - off] += cc[:, :S - off] * d[:, off:]
        cc[:, :S - off] = cc[:, :S - off] * cc[:, off:]
        off *= 2
    advantages.copy_(d)
