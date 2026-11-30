# Linear Recurrence (LeetGPU #82) — pure PyTorch (no custom CUDA) on the
# GB10. h[b,0]=x[b,0]; h[b,t]=a[b,t]*h[b,t-1]+x[b,t]. Blelloch-style
# doubling scan over the associative pair op (a1,x1)⊕(a2,x2) =
# (a1·a2, a2·x1+x2): log2(L) shifted tensor updates, no sequential loop,
# no division (the cumprod/cumsum closed form overflows/NaNs when a
# contains exact zeros or tiny values — a[0]=0 kills P, tiny a underflows
# P to 0 at L=4096). Output via copy_.
import torch


def solve(a: torch.Tensor, x: torch.Tensor, h: torch.Tensor,
          B: int, L: int):
    a = a.clone()
    x = x.clone()
    off = 1
    while off < L:
        xs = x[:, off:].clone()
        x[:, off:] = a[:, off:] * x[:, :-off] + xs
        as_ = a[:, off:].clone()
        a[:, off:] = as_ * a[:, :-off]
        off *= 2
    h.copy_(x)
