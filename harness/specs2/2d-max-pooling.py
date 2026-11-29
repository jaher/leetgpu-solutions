# Phase-2 spec: 2d-max-pooling (LeetGPU #42).
# NCHW max_pool2d with kernel_size/stride/padding; out dims
# (H+2p-k)//s + 1; padding ignored in the max (skip OOB); -1e30 start.
# max of floats = exact; atol=rtol=1e-5. Perf N=4, C=64, H=W=256,
# k=3, s=2, p=1.
import torch


def cases():
    cases = []
    for n, c, h, w, k, s, p in [
            (1, 1, 4, 4, 2, 2, 0), (1, 1, 4, 4, 3, 1, 1),
            (2, 3, 8, 8, 2, 2, 0), (1, 2, 7, 5, 3, 2, 1),
            (4, 64, 256, 256, 3, 2, 1)]:
        x = torch.empty(n, c, h, w, device="cuda").uniform_(-10, 10)
        ho = (h + 2 * p - k) // s + 1
        wo = (w + 2 * p - k) // s + 1
        o = torch.full((n, c, ho, wo), 777.0, device="cuda")
        cases.append((x, o, n, c, h, w, k, s, p))
    return cases


def check(args):
    x, o, n, c, h, w, k, s, p = args
    ref = torch.nn.functional.max_pool2d(x, k, s, p)
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
